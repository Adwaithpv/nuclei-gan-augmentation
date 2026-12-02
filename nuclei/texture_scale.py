"""Fit a segmenter with aligned image texture and field-of-view variation on GAN crops."""

import argparse
from dataclasses import asdict
from pathlib import Path

from filelock import FileLock
import numpy as np
from scipy.ndimage import gaussian_filter
import torch
from torch.nn import functional as F

from .data import load_field
from .metrics import aggregate_fields, field_metrics
from .models import Segmenter
from .study import digest, lock_record, published_fields, read_json, write_json
from .training import (_batch, _save_model, _seed_model, _segmentation_loss, _tensor, load_renderer,
                       predict_instances)
from .transforms import condition, intensity_parameters, sample_crop, targets
from .weak_training import _comparator


@torch.no_grad()
def textured_crop(renderer, real, labels, size, device):
    maps = _tensor(condition(labels, renderer.conditioning)[None], device)
    synthetic = renderer(maps)
    residual = real - gaussian_filter(real, sigma=1.5, mode="reflect")
    composite = (synthetic + .75 * _tensor(residual[None, None], device)).clamp(0, 1)
    composite = F.interpolate(composite, (size, size), mode="bilinear", align_corners=False, antialias=True)
    # Use integer pixel-center coordinates to keep categorical IDs exact at every scale.
    y = ((np.arange(size) + .5) * labels.shape[0] / size).astype(int)
    x = ((np.arange(size) + .5) * labels.shape[1] / size).astype(int)
    return composite[0], labels[np.ix_(y, x)]


def fit(fields, validation, renderer, seed, cfg, output, device):
    if cfg.batch_size != 2 or cfg.synthetic_fraction != .5:
        raise ValueError("The matched experiment uses one real and one synthetic crop per update.")
    _seed_model(seed)
    model = Segmenter(cfg.width).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    spatial, intensity, mixture, synthesis = (np.random.default_rng([seed, k]) for k in (2, 3, 4, 13))
    history = []
    best = -1
    for step in range(1, cfg.segmenter_steps + 1):
        model.train()
        images, masks = _batch(fields, cfg, spatial)
        masks = list(masks)
        x = _tensor(images, device)
        slot = int(mixture.choice(cfg.batch_size, size=1, replace=False)[0])
        fov = 8 * round(np.exp(synthesis.uniform(np.log(160), np.log(512))) / 8)
        field = fields[synthesis.integers(len(fields))]
        real, labels = sample_crop(*field, fov, synthesis)
        x[slot], masks[slot] = textured_crop(renderer, real, labels, cfg.crop_size, device)
        gain, gamma, offset = _tensor(intensity_parameters(intensity, cfg.batch_size), device).T[:, :, None, None, None]
        x = (gain * x.clamp(0, 1).pow(gamma) + offset).clamp(0, 1)
        y = _tensor(np.stack([targets(m) for m in masks]), device)
        optimizer.zero_grad(set_to_none=True)
        loss = _segmentation_loss(model(x), y)
        loss.backward()
        optimizer.step()
        if step % cfg.validate_every == 0 or step == cfg.segmenter_steps:
            stats = aggregate_fields(field_metrics(m, predict_instances(model, im, cfg, device)) for im, m in validation)
            history.append({"step": step, "instance_f1": stats["instance_f1"], "count_mae": stats["count_mae"]})
            if stats["instance_f1"] > best:
                best = stats["instance_f1"]
                _save_model(output, model, cfg, arm="T", seed=seed, step=step)
    return history


def run(data, base, out):
    if not torch.cuda.is_available():
        raise ValueError("Matched training uses CUDA.")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    cfg, comparator = _comparator(base, out)
    protocol = out / "protocol.json"
    lock_record(protocol, {"comparator": comparator, "config": asdict(cfg), "source_sha256": digest(__file__),
                           "field_of_view_px": [160, 512], "residual_weight": .75, "blur_sigma_px": 1.5,
                           "selection": "BBBC039 validation instance F1 at updates 500 and 1000"})
    fields = {f.id: f for f in published_fields(data)}
    hashes = {}
    validation = None
    for repeat in (1, 2, 3):
        previous = base / "n10" / f"r{repeat}" / "C"
        selection = read_json(previous / "selection.json")
        train_ids, val_ids = selection["train_ids"], selection["validation_ids"]
        if (len(set(train_ids)) != 10 or any(fields[i].split != "train" for i in train_ids)
                or set(val_ids) != {f.id for f in fields.values() if f.split == "validation"}):
            raise ValueError("Source field selection differs from the matched study.")
        directory = out / f"r{repeat}"
        lock_record(directory / "selection.json", {**selection, "arm": "T"})
        checkpoint, record = directory / "segmenter.pt", directory / "training.json"
        if record.exists():
            if read_json(record)["checkpoint_sha256"] != digest(checkpoint):
                raise ValueError(f"Changed checkpoint at {checkpoint}")
        else:
            if (out / "frozen.json").exists():
                raise ValueError("Incomplete frozen study.")
            if validation is None:
                validation = [load_field(fields[i]) for i in val_ids]
            renderer = load_renderer(previous / "renderer.pt", "cuda")
            print(f"Fitting texture and scale augmentation, repeat {repeat}", flush=True)
            history = fit([load_field(fields[i]) for i in train_ids], validation, renderer,
                          selection["seed"], cfg, checkpoint, "cuda")
            write_json(record, {"validation_history": history, "synthetic_presentations": cfg.segmenter_steps,
                                "real_presentations": cfg.segmenter_steps, "checkpoint_sha256": digest(checkpoint)})
        for p in (checkpoint, record, directory / "selection.json"):
            hashes[p.relative_to(out).as_posix()] = digest(p)
    lock_record(out / "frozen.json", {"protocol_sha256": digest(protocol), "sha256": hashes})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data/bbbc039"))
    cli.add_argument("--base", type=Path, default=Path("results/contrast_study_long"))
    cli.add_argument("--out", type=Path, default=Path("results/texture_scale"))
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.out / ".training.lock"), timeout=0):
        run(args.data, args.base, args.out)
