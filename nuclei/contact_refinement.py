"""Scale-aware instance markers for the frozen foreground/boundary U-Net."""

from itertools import product

import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.morphology import h_maxima
from skimage.segmentation import watershed
import torch

from .training import _remove_small


SUPPORTS = ("network", "fluorescence_gated")
IMAGE_WEIGHTS = (0.0, 0.55)
PROMINENCES = (0.08, 0.16, 0.26)
SPACINGS = (0.8, 1.2)


def candidates():
    keys = ("support", "image_weight", "prominence", "spacing")
    return [dict(zip(keys, v)) for v in product(SUPPORTS, IMAGE_WEIGHTS, PROMINENCES, SPACINGS)]


@torch.inference_mode()
def probability_maps(model, image, device="cpu"):
    """Run a frozen segmenter on an already normalized, complete real field."""
    model.eval()
    x = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32)).to(device)
    prob = model(x[None, None])[0].sigmoid().cpu().numpy()
    return prob[0], prob[1]


def _validate(image, foreground, boundary):
    arrays = tuple(np.asarray(a, dtype=np.float32) for a in (image, foreground, boundary))
    if arrays[0].ndim != 2 or not arrays[0].size or any(a.shape != arrays[0].shape for a in arrays):
        raise ValueError("Expected three aligned, nonempty 2D field maps")
    if any(not np.isfinite(a).all() or a.min() < 0 or a.max() > 1 for a in arrays):
        raise ValueError("Image and probability maps must be normalized to [0,1]")
    return arrays


def _support(image, foreground, boundary, config, support):
    mask = foreground >= config.foreground_threshold
    if support == "fluorescence_gated":
        smooth = ndi.gaussian_filter(image, 1.0)
        threshold = float(threshold_otsu(smooth))
        # Strong network foreground can retain dim flanks. Bright fluorescence
        # admits lower-confidence foreground only when the network supports it.
        mask = (mask & (smooth >= 0.45 * threshold)) | ((foreground >= 0.10) & (smooth >= 0.85 * threshold))
    elif support != "network":
        raise ValueError(f"Unknown support {support!r}")
    components = _remove_small(ndi.label(ndi.binary_fill_holes(mask))[0], config.min_area)
    mask = components != 0
    if not mask.any():
        return None
    # Padding makes the field border a valid background pixel even in an all-foreground field.
    d = ndi.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1].astype(np.float32)
    # In a filled disk, the 75th percentile of interior distance equals half its radius.
    radius = float(np.clip(2 * np.percentile(d[mask], 75), 3, max(3, min(64, min(mask.shape) / 8))))
    sigma = max(0.7, 0.18 * radius)
    shape = ndi.gaussian_filter(d, sigma) / radius - 0.15 * ndi.gaussian_filter(boundary, max(0.7, 0.12 * radius))
    light = ndi.gaussian_filter(image, sigma)
    low, high = np.percentile(light[mask], [10, 90])
    light = np.clip((light - low) / max(float(high - low), 1e-3), 0, 1)
    return components, radius, shape, light


def _islands(components):
    """A component-local crop keeps prominence calculations practical on sparse fields."""
    for label, box in enumerate(ndi.find_objects(components), 1):
        if box is not None:
            yield box, components[box] == label


def _peaks(score, obj, prominence):
    # Fixed low exterior gives edge maxima the same prominence meaning as interior maxima.
    surface = np.pad(np.where(obj, score, -2.0), 1, constant_values=-2.0)
    maxima = h_maxima(surface, prominence)[1:-1, 1:-1].astype(bool) & obj
    regions, n = ndi.label(maxima)
    if n == 0:
        return [np.unravel_index(np.argmax(np.where(obj, score, -np.inf)), obj.shape)]
    coords = ndi.maximum_position(score, regions, np.arange(1, n + 1))
    return sorted(coords, key=lambda p: (-score[p], p[0], p[1]))


def _split(score, obj, peaks, spacing):
    accepted = []
    for y, x in peaks:
        if all((int(y)-r)**2 + (int(x)-c)**2 >= spacing**2 for r, c in accepted):
            accepted.append((int(y), int(x)))
    if len(accepted) == 1:
        return obj.astype(np.int32)
    markers = np.zeros(obj.shape, np.int32)
    for i, point in enumerate(accepted, 1):
        markers[point] = i
    return watershed(-score, markers=markers, mask=obj)


def _with_spacing(parts, shape, min_area, spacing):
    result = np.zeros(shape, dtype=np.int32)
    offset = 0
    for box, obj, score, peaks in parts:
        local = _split(score, obj, peaks, spacing)
        result[box][obj] = local[obj] + offset
        offset += int(local.max())
    return _remove_small(result, min_area)


def _variants(image, foreground, boundary, config, options):
    """Reuse computations shared by the locked candidate grid and single-fit inference."""
    image, foreground, boundary = _validate(image, foreground, boundary)
    for support in dict.fromkeys(p["support"] for p in options):
        selected = [p for p in options if p["support"] == support]
        field = _support(image, foreground, boundary, config, support)
        if field is None:
            for p in selected:
                yield p, np.zeros(image.shape, np.int32)
            continue
        components, radius, shape, light = field
        islands = list(_islands(components))
        for weight in dict.fromkeys(p["image_weight"] for p in selected):
            surface = shape + weight * light
            subset = [p for p in selected if p["image_weight"] == weight]
            for h in dict.fromkeys(p["prominence"] for p in subset):
                if h <= 0:
                    raise ValueError("Marker prominence must be positive")
                parts = [(box, obj, surface[box], _peaks(surface[box], obj, h)) for box, obj in islands]
                for p in subset:
                    if p["prominence"] == h:
                        if p["spacing"] <= 0:
                            raise ValueError("Marker spacing must be positive")
                        yield p, _with_spacing(parts, image.shape, config.min_area, p["spacing"] * radius)


def refine_instances(image, foreground, boundary, config, parameters):
    """Return full-field int32 instances using frozen parameters and no annotation input."""
    return next(_variants(image, foreground, boundary, config, [parameters]))[1]
