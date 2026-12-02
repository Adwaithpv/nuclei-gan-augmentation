"""Fit attenuated signed-contact renderers on the frozen long-schedule BBBC039 subsets."""

import argparse
from dataclasses import asdict
import os
from pathlib import Path
from time import perf_counter

from filelock import FileLock
import numpy as np
import torch
from torch.nn import functional as F

from .contrast_training import CONTRAST_WEIGHT, HUBER_BETA, contrast_loss, fit_segmenter, weight_difference
from .data import load_field
from .models import PatchDiscriminator, Renderer
from .study import digest, hardware, lock_record, published_fields, read_json, write_json
from .training import TrainConfig, _batch, _frozen, _save_model, _seed_model, _synchronize, _tensor
from .transforms import condition


GAP_SCALE = 0.28
RUN_FILES = ("renderer.pt", "segmenter.pt", "selection.json", "training.json")


def weak_contrast_loss(fake, real, masks):
    """The signed flank-minus-seam measurement is linear in intensity."""
    return contrast_loss(fake, GAP_SCALE * real, masks, "M")


def fit_weak_renderer(fields, seed, cfg, device):
    _seed_model(seed)
    model = Renderer(cfg.width, "boundary").to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.renderer_learning_rate, betas=(.5, .999))
    disc = PatchDiscriminator(cfg.width).to(device)
    d_optimizer = torch.optim.Adam(disc.parameters(), lr=cfg.renderer_learning_rate, betas=(.5, .999))
    rng = np.random.default_rng([seed, 1])
    history = []
    units = crops = 0
    for _ in range(cfg.renderer_steps):
        imgs, masks = _batch(fields, cfg, rng)
        real = _tensor(imgs, device)
        maps = _tensor(np.stack([condition(m) for m in masks]), device)
        fake = model(maps)
        disc.requires_grad_(True)
        d_optimizer.zero_grad(set_to_none=True)
        d_loss = (F.softplus(-disc(maps, real)).mean() + F.softplus(disc(maps, fake.detach())).mean()) / 2
        d_loss.backward()
        d_optimizer.step()
        disc.requires_grad_(False)
        optimizer.zero_grad(set_to_none=True)
        rec = F.l1_loss(fake, real)
        adv = F.softplus(-disc(maps, fake)).mean()
        aux, n, eligible = weak_contrast_loss(fake, real, masks)
        total = cfg.reconstruction_weight * rec + adv + CONTRAST_WEIGHT * aux
        total.backward()
        optimizer.step()
        units += n
        crops += eligible
        history.append(torch.stack((d_loss.detach(), rec.detach(), adv.detach(), aux.detach())))
    values = torch.stack(history).cpu().numpy().astype(np.float64)
    stats = dict(zip(("mean_discriminator", "mean_l1", "mean_adversarial", "mean_auxiliary"),
                     values.mean(axis=0).tolist()))
    stats.update(eligible_units=units, eligible_crops=crops, positive_auxiliary_steps=int((values[:, 3] > 0).sum()))
    return _frozen(model), stats


def _comparator(base, output):
    frozen = read_json(base / "frozen.json")
    if digest(base / "protocol.json") != frozen["protocol_sha256"]:
        raise ValueError("Comparator protocol differs from freeze")
    protocol = read_json(base / "protocol.json")
    for name, checksum in protocol["source_sha256"].items():
        if digest(Path(__file__).with_name(name)) != checksum:
            raise ValueError(f"Comparator code differs at {name}")
    cfg = TrainConfig(**protocol["config"])
    if (protocol["schedule"], cfg.renderer_steps, cfg.segmenter_steps, cfg.validate_every) != ("long", 800, 1000, 500):
        raise ValueError("Expected the original long schedule")
    hashes = {}
    for repeat in (1, 2, 3):
        for name in RUN_FILES:
            key = f"n10/r{repeat}/C/{name}"
            checksum = digest(base / key)
            if checksum != frozen["sha256"][key]:
                raise ValueError(f"Comparator differs from freeze at {key}")
            hashes[key] = checksum
    return cfg, {"root": Path(os.path.relpath(base, output)).as_posix(),
                 "frozen_sha256": digest(base / "frozen.json"), "sha256": hashes}


def run(data, base, output):
    if not torch.cuda.is_available():
        raise RuntimeError("This matched study requires CUDA")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    cfg, comparator = _comparator(base, output)
    lock_record(output / "protocol.json", {
        "arms": ["W", "C"], "budget": 10, "seeds": [3971, 3972, 3973], "device": "cuda",
        "config": asdict(cfg), "target_gap_scale": GAP_SCALE, "smooth_l1_beta": HUBER_BETA,
        "auxiliary_weight": CONTRAST_WEIGHT,
        "target": "Signed observed U2OS contact contrast multiplied by 0.28, chosen from 0.037/0.133 rounded using previous Kromp and BBBC039 observations.",
        "objective": "Paired reconstruction and adversarial terms use the full original image. Only the target of the contact term is attenuated.",
        "comparator": comparator, "weak_training_sha256": digest(Path(__file__)),
    })
    manifest = {f.id: f for f in published_fields(data)}
    cache = {}
    hashes = {}
    for repeat in (1, 2, 3):
        c_dir = base / "n10" / f"r{repeat}" / "C"
        selection = read_json(c_dir / "selection.json")
        seed = selection["seed"]
        train, val = selection["train_ids"], selection["validation_ids"]
        if (seed != 3970 + repeat or selection["arm"] != "C" or len(train) != len(set(train)) or len(train) != 10
                or len(set(val)) != len(val) or set(val) != {i for i, f in manifest.items() if f.split == "validation"}
                or any(manifest[i].split != "train" for i in train)):
            raise ValueError("Invalid comparator field selection")
        directory = output / "n10" / f"r{repeat}" / "W"
        lock_record(directory / "selection.json", {**selection, "arm": "W"})
        marker = directory / "training.json"
        if marker.exists():
            stats = read_json(marker)
            if any(digest(directory / k) != v for k, v in stats["checkpoint_sha256"].items()):
                raise ValueError(f"Completed checkpoint changed at {directory}")
        else:
            if (output / "frozen.json").exists():
                raise ValueError("Missing W run in frozen study")
            print(f"Training W on ten BBBC039 fields, repeat {repeat}", flush=True)
            for key in train + val:
                if key not in cache:
                    cache[key] = load_field(manifest[key])
            fields = [cache[i] for i in train]
            _synchronize("cuda")
            start = perf_counter()
            renderer, diagnostics = fit_weak_renderer(fields, seed, cfg, "cuda")
            _save_model(directory / "renderer.pt", renderer, cfg, conditioning=renderer.conditioning, arm="W", seed=seed)
            _synchronize("cuda")
            renderer_seconds = perf_counter() - start
            diagnostics["max_weight_difference_vs_C"] = weight_difference(directory / "renderer.pt", c_dir / "renderer.pt")
            if diagnostics["positive_auxiliary_steps"] == 0 or diagnostics["max_weight_difference_vs_C"] <= 0:
                raise RuntimeError("The added contact loss produced no measurable training change")
            start = perf_counter()
            stats = fit_segmenter(fields, [cache[i] for i in val], renderer, "W", seed, cfg, directory / "segmenter.pt", "cuda")
            _synchronize("cuda")
            stats.update(renderer_seconds=renderer_seconds, segmenter_seconds=perf_counter()-start,
                         renderer_steps=cfg.renderer_steps, segmenter_steps=cfg.segmenter_steps,
                         renderer_diagnostics=diagnostics, **hardware("cuda"))
            stats["checkpoint_sha256"] = {k: digest(directory / k) for k in ("segmenter.pt", "renderer.pt")}
            write_json(marker, stats)
        for name in RUN_FILES:
            path = directory / name
            hashes[path.relative_to(output).as_posix()] = digest(path)
    lock_record(output / "frozen.json", {"protocol_sha256": digest(output / "protocol.json"),
                                        "sha256": hashes, "comparator": comparator})
    print(f"Frozen W and the paired C references at {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/bbbc039"))
    parser.add_argument("--base", type=Path, default=Path("results/contrast_study_long"))
    parser.add_argument("--out", type=Path, default=Path("results/weak_study"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.out / ".training.lock"), timeout=0):
        run(args.data, args.base, args.out)


if __name__ == "__main__":
    main()
