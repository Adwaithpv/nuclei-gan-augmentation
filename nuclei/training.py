"""Paired renderer training, matched downstream training, and whole-field inference."""

from dataclasses import asdict, dataclass
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import watershed
import torch
from torch.nn import functional as F

from .metrics import aggregate_fields, field_metrics
from .models import PatchDiscriminator, Renderer, Segmenter
from .transforms import condition, intensity_parameters, sample_crop, targets


@dataclass(frozen=True)
class TrainConfig:
    crop_size: int = 256
    batch_size: int = 4
    width: int = 16
    renderer_steps: int = 1000
    segmenter_steps: int = 1000
    validate_every: int = 250
    learning_rate: float = 0.001
    renderer_learning_rate: float = 0.0002
    reconstruction_weight: float = 100.0
    synthetic_fraction: float = 0.5
    foreground_threshold: float = 0.5
    boundary_threshold: float = 0.5
    min_area: int = 12

    def __post_init__(self):
        if self.crop_size < 8 or self.width < 2:
            raise ValueError("U-Net requires crop_size >= 8 and width >= 2")
        if min(self.batch_size, self.segmenter_steps, self.validate_every, self.min_area) < 1 or self.renderer_steps < 0:
            raise ValueError("Batch size, segmenter updates, validation interval and min_area must be positive")
        rates = [self.learning_rate, self.renderer_learning_rate, self.reconstruction_weight]
        if not all(np.isfinite(x) and x > 0 for x in rates):
            raise ValueError("Learning rates and reconstruction weight must be positive and finite")
        if not all(0 <= x <= 1 for x in [self.synthetic_fraction, self.foreground_threshold, self.boundary_threshold]):
            raise ValueError("Mixture fraction and probability thresholds must lie in [0,1]")


def _seed_model(seed):
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _tensor(array, device):
    return torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32)).to(device)


def _synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def _save_model(path, model, config, **metadata):
    payload = {"weights": model.state_dict(), "config": asdict(config), **metadata}
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _frozen(model):
    return model.eval().requires_grad_(False)


def load_segmenter(path, device="cpu"):
    payload = torch.load(path, map_location=device, weights_only=True)
    model = Segmenter(payload["config"]["width"]).to(device)
    model.load_state_dict(payload["weights"])
    return _frozen(model)


def load_renderer(path, device="cpu"):
    payload = torch.load(path, map_location=device, weights_only=True)
    model = Renderer(payload["config"]["width"], payload["conditioning"]).to(device)
    model.load_state_dict(payload["weights"])
    return _frozen(model)


@torch.inference_mode()
def render(model, mask, device="cpu"):
    """Produce a normalized image for an intended instance layout."""
    model.eval()
    maps = _tensor(condition(mask, model.conditioning), device)
    return model(maps[None])[0, 0].cpu().numpy()


def _remove_small(labels, min_area):
    sizes = np.bincount(labels.ravel())
    keep = sizes >= min_area
    keep[0] = False
    return np.where(keep, keep.cumsum(), 0).astype(np.int32)[labels]


def separate_instances(foreground, boundary, config):
    """Watershed from predicted interiors on the full field, with fixed thresholds."""
    components, _ = ndi.label(foreground >= config.foreground_threshold)
    components = _remove_small(components, config.min_area)
    mask = components != 0
    if not mask.any():
        return components
    distance = ndi.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    seeds, _ = ndi.label(mask & (boundary < config.boundary_threshold))
    seeds = _remove_small(seeds, max(1, config.min_area // 4))
    seeded = np.zeros(components.max() + 1, dtype=bool)
    seeded[components[seeds != 0]] = True
    missing = np.flatnonzero(~seeded)[1:]  # skip background
    if len(missing):
        centers = np.asarray(ndi.maximum_position(distance, components, missing))
        first = seeds.max() + 1
        seeds[tuple(centers.T)] = np.arange(first, first + len(centers))
    instances = watershed(4.0 * boundary - distance, markers=seeds, mask=mask)
    return _remove_small(instances, config.min_area)


@torch.inference_mode()
def predict_instances(model, image, config, device="cpu"):
    """Infer both maps on the complete field before counting or labeling objects."""
    model.eval()
    logits = model(_tensor(image[None, None], device))
    foreground, boundary = logits[0].sigmoid().cpu().numpy()
    return separate_instances(foreground, boundary, config)


def _batch(fields, config, rng):
    examples = []
    for index in rng.integers(len(fields), size=config.batch_size):
        image, mask = fields[index]
        examples.append(sample_crop(image, mask, config.crop_size, rng))
    images, masks = zip(*examples)
    return np.stack(images)[:, None], masks


def _train_renderer(fields, arm, seed, config, device):
    mode = "binary" if arm == "B" else "boundary"
    _seed_model(seed)
    model = Renderer(config.width, mode).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.renderer_learning_rate, betas=(0.5, 0.999))
    disc = None
    if arm != "D":
        disc = PatchDiscriminator(config.width).to(device)
        disc_optimizer = torch.optim.Adam(disc.parameters(), lr=config.renderer_learning_rate, betas=(0.5, 0.999))
    rng = np.random.default_rng([seed, 1])
    for _ in range(config.renderer_steps):
        images, masks = _batch(fields, config, rng)
        real = _tensor(images, device)
        maps = _tensor(np.stack([condition(m, mode) for m in masks]), device)
        fake = model(maps)

        if disc is not None:
            disc.requires_grad_(True)
            disc_optimizer.zero_grad(set_to_none=True)
            # softplus(logit) = BCE(logit, fake); softplus(-logit) = BCE(logit, real).
            loss_d = (F.softplus(-disc(maps, real)).mean() + F.softplus(disc(maps, fake.detach())).mean()) / 2
            loss_d.backward()
            disc_optimizer.step()
            disc.requires_grad_(False)

        optimizer.zero_grad(set_to_none=True)
        loss_g = config.reconstruction_weight * F.l1_loss(fake, real)
        if disc is not None:
            loss_g = loss_g + F.softplus(-disc(maps, fake)).mean()
        loss_g.backward()
        optimizer.step()
    return _frozen(model)


def _segmentation_loss(logits, truth):
    prob = logits.sigmoid()
    dimensions = (0, 2, 3)
    overlap = (prob * truth).sum(dimensions)
    soft_dice = (2 * overlap + 1) / (prob.sum(dimensions) + truth.sum(dimensions) + 1)
    return F.binary_cross_entropy_with_logits(logits, truth) + (1 - soft_dice).mean()


def train_arm(train_fields, val_fields, arm, seed, config, out_dir, device="cpu"):
    """Train on the selected field pairs and select a checkpoint on real validation fields."""
    if arm not in {"A", "B", "C", "D"} or len(train_fields) == 0 or len(val_fields) == 0:
        raise ValueError("Provide arm A/B/C/D and nonempty training and validation field sequences")
    if arm != "A" and config.renderer_steps < 1:
        raise ValueError("A rendering arm requires at least one renderer update")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(seed)
    _synchronize(device)
    start = perf_counter()
    renderer = None
    renderer_seconds = 0.0
    if arm != "A":
        renderer = _train_renderer(train_fields, arm, seed, config, device)
        _save_model(out_dir / "renderer.pt", renderer, config, conditioning=renderer.conditioning, arm=arm, seed=seed)
        _synchronize(device)
        renderer_seconds = perf_counter() - start

    start = perf_counter()
    # Reset after renderer training so architecture, initialization, field draws,
    # transforms, and intensity perturbations match across all four arms.
    _seed_model(seed)
    model = Segmenter(config.width).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    spatial_rng = np.random.default_rng([seed, 2])
    intensity_rng = np.random.default_rng([seed, 3])
    mixture_rng = np.random.default_rng([seed, 4])
    history = []
    best_score, best_step = -1.0, 0
    n_synthetic = 0
    for step in range(1, config.segmenter_steps + 1):
        model.train()
        images, masks = _batch(train_fields, config, spatial_rng)
        x = _tensor(images, device)
        if renderer is not None:
            # Fractional slots (e.g. odd batch sizes) carry across updates.
            count = int(config.synthetic_fraction * step * config.batch_size) - n_synthetic
            slots = mixture_rng.choice(config.batch_size, size=count, replace=False)
            if count:
                maps = np.stack([condition(masks[i], renderer.conditioning) for i in slots])
                with torch.no_grad():
                    x[torch.as_tensor(slots, device=device)] = renderer(_tensor(maps, device))
            n_synthetic += count
        params = _tensor(intensity_parameters(intensity_rng, config.batch_size), device)
        gain, gamma, offset = params.T[:, :, None, None, None]
        x = (gain * x.clamp(0, 1).pow(gamma) + offset).clamp(0, 1)
        y = _tensor(np.stack([targets(m) for m in masks]), device)
        optimizer.zero_grad(set_to_none=True)
        loss = _segmentation_loss(model(x), y)
        loss.backward()
        optimizer.step()
        if step % config.validate_every == 0 or step == config.segmenter_steps:
            scores = aggregate_fields(
                field_metrics(mask, predict_instances(model, image, config, device))
                for image, mask in val_fields
            )
            score = scores["instance_f1"]
            history.append({"step": step, "instance_f1": score, "count_mae": scores["count_mae"]})
            if score > best_score:
                best_score, best_step = score, step
                _save_model(out_dir / "segmenter.pt", model, config, arm=arm, seed=seed, step=step)
    _synchronize(device)
    return {
        "renderer_seconds": renderer_seconds, "segmenter_seconds": perf_counter() - start,
        "renderer_steps": config.renderer_steps if renderer is not None else 0,
        "segmenter_steps": config.segmenter_steps, "real_presentations": config.batch_size * config.segmenter_steps - n_synthetic,
        "synthetic_presentations": n_synthetic, "best_step": best_step,
        "best_validation_f1": best_score, "validation_history": history,
    }
