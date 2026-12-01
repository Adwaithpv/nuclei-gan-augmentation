"""Paired field sampling and mask representations used in every arm."""

import numpy as np
from scipy import ndimage as ndi


def targets(mask):
    """Return foreground and inner, 4-connected instance boundaries (including contacts)."""
    mask = np.asarray(mask)
    if mask.ndim != 2 or not np.issubdtype(mask.dtype, np.integer) or np.any(mask < 0):
        raise ValueError("Expected a 2-D mask of nonnegative integer instance IDs")
    padded = np.pad(mask, 1, mode="constant")
    foreground = mask != 0
    boundary = foreground & (
        (mask != padded[:-2, 1:-1]) | (mask != padded[2:, 1:-1])
        | (mask != padded[1:-1, :-2]) | (mask != padded[1:-1, 2:])
    )
    return np.stack((foreground, boundary)).astype(np.float32)


def condition(mask, mode="boundary"):
    """Encode [foreground, boundary, normalized per-instance distance to boundary]."""
    foreground, boundary = targets(mask)
    result = np.zeros((3, *mask.shape), dtype=np.float32)
    result[0] = foreground
    if mode == "binary":
        return result
    if mode != "boundary":
        raise ValueError(f"Unknown conditioning mode {mode!r}")
    result[1] = boundary
    # Compute the EDT on each object separately. Compact labels keep lookup costs
    # bounded by crop size even if an input annotation uses very large sparse IDs.
    ids, inverse = np.unique(mask, return_inverse=True)
    compact = inverse.reshape(mask.shape)
    if ids[0] != 0:
        compact = compact + 1
    for label, box in enumerate(ndi.find_objects(compact), start=1):
        if box is None:
            continue
        interior = (compact[box] == label) & (boundary[box] == 0)
        if np.any(interior):
            distance = ndi.distance_transform_edt(interior)
            result[2][box][interior] = distance[interior] / distance.max()
    return result


def sample_crop(image, mask, crop_size, rng):
    """Crop with matched flips, right-angle rotations and modest anisotropic scaling.

    Coordinates are drawn on the full source field. Scaling uses linear interpolation
    for fluorescence and nearest-neighbor interpolation for categorical instance IDs.
    """
    if image.shape != mask.shape or image.ndim != 2 or crop_size < 1:
        raise ValueError("Expected an aligned 2-D image/mask and a positive crop size")
    field_size = np.asarray(image.shape)
    # When a field is smaller than a crop, the transform fits it to the crop.
    scale = np.minimum(rng.uniform(0.92, 1.08, size=2), (field_size - 1) / max(crop_size - 1, 1))
    extent = scale * (crop_size - 1)
    offset = rng.uniform(0, np.maximum(0, field_size - 1 - extent))
    transform = np.diag(scale)
    shape = (crop_size, crop_size)
    image_crop = ndi.affine_transform(image, transform, offset, shape, output=np.float32,
                                      order=1, mode="nearest", prefilter=False)
    mask_crop = ndi.affine_transform(mask, transform, offset, shape, order=0,
                                     mode="nearest", prefilter=False)
    rotation = int(rng.integers(4))
    image_crop = np.rot90(image_crop, rotation)
    mask_crop = np.rot90(mask_crop, rotation)
    if rng.random() < 0.5:
        image_crop = np.fliplr(image_crop)
        mask_crop = np.fliplr(mask_crop)
    return np.ascontiguousarray(image_crop), np.ascontiguousarray(mask_crop)


def intensity_parameters(rng, batch_size):
    """Draw matched post-render gain, gamma, and offset per sample."""
    return np.stack((rng.uniform(0.85, 1.15, batch_size), rng.uniform(0.85, 1.15, batch_size),
                     rng.uniform(-0.035, 0.035, batch_size)), axis=1).astype(np.float32)
