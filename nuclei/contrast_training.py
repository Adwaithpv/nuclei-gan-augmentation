"""Fit paired contrast-loss experiments on the three published-study ten-field subsets."""

import argparse
from dataclasses import asdict, replace
import hashlib
from pathlib import Path
from time import perf_counter

from filelock import FileLock
import numpy as np
from scipy import ndimage as ndi
import torch
from torch.nn import functional as F

from .contacts import _adjacent_pairs, _crop_slices, _regions
from .data import load_field
from .metrics import aggregate_fields, field_metrics
from .models import PatchDiscriminator, Renderer, Segmenter
from .study import digest, hardware, lock_record, published_fields, read_json, write_json
from .training import (TrainConfig, _batch, _frozen, _save_model, _seed_model, _segmentation_loss,
                       _synchronize, _tensor, predict_instances)
from .transforms import condition, intensity_parameters, targets


ARMS = ("B", "C", "S", "M")
CONTRAST_WEIGHT = 25.0
HUBER_BETA = 0.05
CONTOUR_TARGET = 0.10


def _stencils(mask, arm):
    """Yield local signed, unit-mass contrast weights for every eligible target."""
    ids, labels = np.unique(mask, return_inverse=True)
    labels = labels.reshape(mask.shape)
    if ids[0] != 0:
        labels = labels + 1
    boxes = ndi.find_objects(labels)
    if arm == "S":
        for label, box in enumerate(boxes, 1):
            if box is None or any(s.start == 0 or s.stop == n for s, n in zip(box, mask.shape)):
                continue
            obj = labels[box] == label
            interior = ndi.binary_erosion(obj)  # cardinal inner boundary, including contacts
            edge = obj & ~interior
            depth = ndi.distance_transform_edt(interior)
            flank = obj & (depth >= 3) & (depth <= 6)
            if flank.sum() >= 8 and edge.sum() >= 8:
                yield box, (flank / flank.sum() - edge / edge.sum()).astype(np.float32)
        return
    if arm != "M":
        raise ValueError("A contrast stencil requires S or M")
    for a, b in _adjacent_pairs(labels, 8):
        box = tuple(slice(min(x.start, y.start), max(x.stop, y.stop))
                    for x, y in zip(boxes[a-1], boxes[b-1]))
        if _crop_slices(box, mask.shape, mask.shape[0]) is None:
            continue
        regions = _regions(labels[box], a, b, 8)
        if regions is not None:
            _, (seam_a, seam_b, flank_a, flank_b) = regions
            weight = (flank_a / flank_a.sum() + flank_b / flank_b.sum()
                      - seam_a / seam_a.sum() - seam_b / seam_b.sum()) * 0.5
            yield box, weight.astype(np.float32)


def contrast_loss(fake, real, masks, arm):
    """Smooth-L1 averaged over observations in a crop, then over eligible crops."""
    crop_losses = []
    n_units = 0
    for i, mask in enumerate(masks):
        stencils = list(_stencils(mask, arm))
        if not stencils:
            continue
        # Do all reductions in a single tensor call per crop without per-object GPU syncs.
        weights = np.zeros((len(stencils), *mask.shape), dtype=np.float32)
        for j, (box, weight) in enumerate(stencils):
            weights[j][box] = weight
        weights = _tensor(weights, fake.device)
        if arm == "M":
            error = ((fake[i, 0] - real[i, 0]) * weights).sum(dim=(1, 2))
        else:
            gap = (fake[i, 0] * weights).sum(dim=(1, 2))
            error = (CONTOUR_TARGET - gap).clamp(min=0)
        crop_losses.append(F.smooth_l1_loss(error, torch.zeros_like(error), beta=HUBER_BETA))
        n_units += len(stencils)
    if not crop_losses:
        return fake.sum() * 0, 0, 0
    return torch.stack(crop_losses).mean(), n_units, len(crop_losses)


def fit_renderer(fields, arm, seed, cfg, device):
    _seed_model(seed)
    mode = "binary" if arm == "B" else "boundary"
    model = Renderer(cfg.width, mode).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.renderer_learning_rate, betas=(.5, .999))
    disc = PatchDiscriminator(cfg.width).to(device)
    d_optimizer = torch.optim.Adam(disc.parameters(), lr=cfg.renderer_learning_rate, betas=(.5, .999))
    rng = np.random.default_rng([seed, 1])
    recorder = []
    units = eligible_crops = 0
    for _ in range(cfg.renderer_steps):
        images, masks = _batch(fields, cfg, rng)
        real = _tensor(images, device)
        maps = _tensor(np.stack([condition(m, mode) for m in masks]), device)
        fake = model(maps)
        disc.requires_grad_(True)
        d_optimizer.zero_grad(set_to_none=True)
        loss_d = (F.softplus(-disc(maps, real)).mean() + F.softplus(disc(maps, fake.detach())).mean()) / 2
        loss_d.backward()
        d_optimizer.step()
        disc.requires_grad_(False)
        optimizer.zero_grad(set_to_none=True)
        rec = F.l1_loss(fake, real)
        adv = F.softplus(-disc(maps, fake)).mean()
        total = cfg.reconstruction_weight * rec + adv
        aux = torch.zeros((), device=device)
        if arm in ("S", "M"):
            aux, count, eligible = contrast_loss(fake, real, masks, arm)
            total = total + CONTRAST_WEIGHT * aux
            units += count
            eligible_crops += eligible
        total.backward()
        optimizer.step()
        recorder.append(torch.stack((loss_d.detach(), rec.detach(), adv.detach(), aux.detach())))
    values = torch.stack(recorder).cpu().numpy().astype(np.float64)
    diagnostics = dict(zip(("mean_discriminator", "mean_l1", "mean_adversarial", "mean_auxiliary"), values.mean(axis=0).tolist()))
    diagnostics.update(eligible_units=units, eligible_crops=eligible_crops,
                       positive_auxiliary_steps=int(np.count_nonzero(values[:, 3] > 0)))
    return _frozen(model), diagnostics


def fit_segmenter(fields, validation, renderer, arm, seed, cfg, path, device):
    """Use the original crop/intensity/slot streams and validation criterion with a frozen renderer."""
    _seed_model(seed)
    model = Segmenter(cfg.width).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    spatial, intensity, mixture = (np.random.default_rng([seed, i]) for i in (2, 3, 4))
    synthetic_count = 0
    best, best_step = -1.0, 0
    history = []
    for step in range(1, cfg.segmenter_steps + 1):
        model.train()
        images, masks = _batch(fields, cfg, spatial)
        x = _tensor(images, device)
        count = int(cfg.synthetic_fraction * step * cfg.batch_size) - synthetic_count
        slots = mixture.choice(cfg.batch_size, size=count, replace=False)
        if count:
            maps = np.stack([condition(masks[i], renderer.conditioning) for i in slots])
            with torch.no_grad():
                x[torch.as_tensor(slots, device=device)] = renderer(_tensor(maps, device))
        synthetic_count += count
        params = _tensor(intensity_parameters(intensity, cfg.batch_size), device)
        gain, gamma, offset = params.T[:, :, None, None, None]
        x = (gain * x.clamp(0, 1).pow(gamma) + offset).clamp(0, 1)
        y = _tensor(np.stack([targets(m) for m in masks]), device)
        optimizer.zero_grad(set_to_none=True)
        loss = _segmentation_loss(model(x), y)
        loss.backward()
        optimizer.step()
        if step % cfg.validate_every == 0 or step == cfg.segmenter_steps:
            scores = aggregate_fields(field_metrics(m, predict_instances(model, image, cfg, device))
                                      for image, m in validation)
            score = scores["instance_f1"]
            history.append({"step": step, "instance_f1": score, "count_mae": scores["count_mae"]})
            if score > best:
                best, best_step = score, step
                _save_model(path, model, cfg, arm=arm, seed=seed, step=step)
    return {"best_step": best_step, "best_validation_f1": best, "validation_history": history,
            "synthetic_presentations": synthetic_count,
            "real_presentations": cfg.batch_size * cfg.segmenter_steps - synthetic_count}


def weight_difference(first, second):
    left, right = [torch.load(p, map_location="cpu", weights_only=True)["weights"] for p in (first, second)]
    return float(max((left[k] - right[k]).abs().max().item() for k in left))


def run(schedule, data, base, output):
    if not torch.cuda.is_available():
        raise RuntimeError("The locked comparison requires CUDA for every arm")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    frozen = read_json(base / "frozen.json")
    if digest(base / "study.json") != frozen["study_sha256"]:
        raise ValueError("Original study checksum mismatch")
    study = read_json(base / "study.json")
    cfg = TrainConfig(**study["config"]["training"])
    if schedule == "long":
        cfg = replace(cfg, renderer_steps=800, segmenter_steps=1000, validate_every=500)
    lock_record(output / "protocol.json", {
        "schedule": schedule, "base_study": frozen["study_sha256"], "arms": list(ARMS),
        "budget": 10, "repeats": [1, 2, 3], "device": "cuda", "config": asdict(cfg),
        "smooth_l1_beta": HUBER_BETA, "auxiliary_weight": CONTRAST_WEIGHT, "sharpening_target": CONTOUR_TARGET,
        "M": "Mean per eligible contact smooth-L1 of signed generated minus observed bilateral flank-seam gap",
        "S": "Mean per complete nucleus smooth-L1 of positive deficit below fixed interior-minus-contour gap",
        "source_sha256": {name: digest(Path(__file__).with_name(name)) for name in
                          ("contrast_training.py", "contacts.py", "training.py", "models.py", "transforms.py", "data.py", "metrics.py")},
    })
    manifest = {f.id: f for f in published_fields(data)}
    validation = None
    validation_ids = None
    all_hashes = {}
    for repeat in (1, 2, 3):
        key = f"main/n10/r{repeat}/C/selection.json"
        if digest(base / key) != frozen["sha256"][key]:
            raise ValueError("Original field selection checksum mismatch")
        selection = read_json(base / key)
        seed = selection["seed"]
        source = [manifest[i] for i in selection["train_ids"]]
        val = [manifest[i] for i in selection["validation_ids"]]
        if len(source) != 10 or any(f.split != "train" for f in source) or any(f.split != "validation" for f in val):
            raise ValueError("Invalid field selection")
        if validation is None:
            validation_ids = selection["validation_ids"]
            validation = [load_field(f) for f in val]
        if validation_ids != selection["validation_ids"]:
            raise ValueError("Validation selection differs across repeats")
        fields = [load_field(f) for f in source]
        for arm in ARMS:
            directory = output / "n10" / f"r{repeat}" / arm
            lock_record(directory / "selection.json", {**selection, "arm": arm, "schedule": schedule})
            marker = directory / "training.json"
            if marker.exists():
                recorded = read_json(marker)
                if any(digest(directory / name) != recorded["checkpoint_sha256"][name]
                       for name in ("renderer.pt", "segmenter.pt")):
                    raise ValueError(f"Completed checkpoint changed at {directory}")
            else:
                if (output / "frozen.json").exists():
                    raise ValueError("Completed run missing from frozen output")
                print(f"Training {schedule} repeat {repeat} arm {arm}", flush=True)
                _synchronize("cuda")
                start = perf_counter()
                renderer, diagnostics = fit_renderer(fields, arm, seed, cfg, "cuda")
                rp = directory / "renderer.pt"
                _save_model(rp, renderer, cfg, conditioning=renderer.conditioning, arm=arm, seed=seed)
                _synchronize("cuda")
                renderer_seconds = perf_counter() - start
                if arm in ("S", "M"):
                    diff = weight_difference(rp, directory.parent / "C" / "renderer.pt")
                    if diagnostics["positive_auxiliary_steps"] == 0 or diff <= 0:
                        raise RuntimeError(f"Contrast objective inactive in {directory}")
                    diagnostics["max_weight_difference_vs_C"] = diff
                start = perf_counter()
                info = fit_segmenter(fields, validation, renderer, arm, seed, cfg, directory / "segmenter.pt", "cuda")
                _synchronize("cuda")
                info.update(renderer_seconds=renderer_seconds, segmenter_seconds=perf_counter()-start,
                            renderer_steps=cfg.renderer_steps, segmenter_steps=cfg.segmenter_steps,
                            renderer_diagnostics=diagnostics, **hardware("cuda"))
                info["checkpoint_sha256"] = {n: digest(directory / n) for n in ("renderer.pt", "segmenter.pt")}
                write_json(marker, info)
            for name in ("renderer.pt", "segmenter.pt", "training.json", "selection.json"):
                path = directory / name
                all_hashes[path.relative_to(output).as_posix()] = digest(path)
    lock_record(output / "frozen.json", {"protocol_sha256": digest(output / "protocol.json"), "sha256": all_hashes})
    print(f"Frozen {schedule} at {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedule", choices=("compact", "long"), required=True)
    parser.add_argument("--data", type=Path, default=Path("data/bbbc039"))
    parser.add_argument("--base", type=Path, default=Path("results/bbbc039"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    output = args.out or Path("results") / ("contrast_study" if args.schedule == "compact" else "contrast_study_long")
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / ".training.lock"), timeout=0):
        run(args.schedule, args.data, args.base, output)


if __name__ == "__main__":
    main()
