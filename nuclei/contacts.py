"""Field-level sampling and paired measurements at annotated nucleus contacts."""

from dataclasses import dataclass
import hashlib

import numpy as np
from scipy import ndimage as ndi


@dataclass(frozen=True)
class Contact:
    crop: tuple[slice, slice]
    a: int
    b: int
    length: int
    n_eligible: int
    seam_a: np.ndarray
    seam_b: np.ndarray
    flank_a: np.ndarray
    flank_b: np.ndarray
    remote: np.ndarray

    @property
    def seam(self):
        return self.seam_a | self.seam_b

    @property
    def flank(self):
        return self.flank_a | self.flank_b


def _adjacent_pairs(labels, min_length):
    """Count shared cardinal edges once each, independently of original ID magnitude."""
    pairs = []
    for left, right in ((labels[:, :-1], labels[:, 1:]), (labels[:-1], labels[1:])):
        edges = (left > 0) & (right > 0) & (left != right)
        pairs.append(np.sort(np.stack((left[edges], right[edges]), axis=1), axis=1))
    keys, counts = np.unique(np.concatenate(pairs), axis=0, return_counts=True)
    return keys[counts >= min_length]


def _crop_slices(box, shape, size):
    """Center the crop around the pair, constrained by field and context margins."""
    slices = []
    for axis, extent in zip(box, shape):
        first = max(0, axis.stop + 8 - size)
        last = min(extent - size, axis.start - 8)
        if first > last:
            return None
        start = min(last, max(first, (axis.start + axis.stop - size) // 2))
        slices.append(slice(start, start + size))
    return tuple(slices)


def _regions(pair_image, a, b, min_length):
    """Work in a tight bounding box around both objects; all distances are pixels."""
    obj_a, obj_b = pair_image == a, pair_image == b
    union = obj_a | obj_b
    # Keep edges where both endpoint pixels are insulated from the outer contour
    # and third nuclei by an eight-neighbor ring of pixels in the target pair.
    safe = ndi.binary_erosion(union, structure=np.ones((3, 3), dtype=bool))
    seam = np.zeros_like(union)
    length = 0
    for axis in (0, 1):
        left = (slice(None, -1), slice(None)) if axis == 0 else (slice(None), slice(None, -1))
        right = (slice(1, None), slice(None)) if axis == 0 else (slice(None), slice(1, None))
        shared = safe[left] & safe[right] & (pair_image[left] != pair_image[right])
        seam[left] |= shared
        seam[right] |= shared
        length += int(shared.sum())
    if length < min_length:
        return None
    seam_a, seam_b = seam & obj_a, seam & obj_b
    # The second erosion gives flank measurements a two-pixel outer-contour buffer.
    safe_flank = ndi.binary_erosion(safe, structure=np.ones((3, 3), dtype=bool))
    flanks = []
    for obj, side in ((obj_a, seam_a), (obj_b, seam_b)):
        distance = ndi.distance_transform_edt(~side)
        flank = obj & safe_flank & (distance >= 3) & (distance <= 6)
        if np.count_nonzero(flank) < 8:
            return None
        flanks.append(flank)
    return length, (seam_a, seam_b, *flanks)


def pick_contact(mask, field_id, crop_size=256, min_length=8, *, seed=2026):
    """Select one eligible pair by seeded hash, using only full-field annotations.

    The two complete nuclei and an eight-pixel margin must fit inside one square
    crop. Length counts shared edges after excluding outer contour/junction
    neighborhoods. At least eight flank pixels must remain on each side.
    """
    mask = np.asarray(mask)
    if mask.ndim != 2 or not mask.size or mask.dtype.kind not in "ui" or mask.min() < 0:
        raise ValueError("Expected a nonempty field of nonnegative integer instance IDs")
    if crop_size < 1 or min_length < 1:
        raise ValueError("Crop size and minimum contact length must be positive")
    if min(mask.shape) < crop_size:
        return None
    ids, compact = np.unique(mask, return_inverse=True)
    compact = compact.reshape(mask.shape)
    if ids[0] != 0:
        compact = compact + 1
        ids = np.concatenate((np.zeros(1, dtype=ids.dtype), ids))
    boxes = ndi.find_objects(compact)
    chosen = None
    best_rank = None
    n_eligible = 0
    for index_a, index_b in _adjacent_pairs(compact, min_length):
        box_a, box_b = boxes[index_a - 1], boxes[index_b - 1]
        box = tuple(slice(min(x.start, y.start), max(x.stop, y.stop)) for x, y in zip(box_a, box_b))
        crop = _crop_slices(box, mask.shape, crop_size)
        if crop is None:
            continue
        a, b = int(ids[index_a]), int(ids[index_b])
        regions = _regions(mask[box], a, b, min_length)
        if regions is None:
            continue
        n_eligible += 1
        rank = hashlib.sha256(f"{seed}\0{field_id}\0{a}\0{b}".encode("utf-8")).digest()
        if best_rank is None or rank < best_rank:
            best_rank = rank
            chosen = (crop, box, a, b, regions)
    if chosen is None:
        return None
    crop, box, a, b, (length, regions) = chosen
    cropped = mask[crop]
    placement = tuple(slice(x.start - y.start, x.stop - y.start) for x, y in zip(box, crop))
    expanded = []
    for region in regions:
        full = np.zeros(cropped.shape, dtype=bool)
        full[placement] = region
        expanded.append(full)
    union = (cropped == a) | (cropped == b)
    remote = (cropped > 0) & (ndi.distance_transform_edt(~union) >= 20)
    return Contact(crop, a, b, length, n_eligible, *expanded, remote)


def merge_pair(mask_crop, contact):
    """Return a copy in which the selected second ID is replaced by the first."""
    if mask_crop.shape != contact.seam_a.shape:
        raise ValueError("Pass the crop identified by contact.crop")
    merged = mask_crop.copy()
    merged[mask_crop == contact.b] = contact.a
    return merged


def summarize_contact(image_crop, contact):
    """Contrast is mean flank intensity minus mean seam intensity, balancing the two sides."""
    image = np.asarray(image_crop)
    if image.shape != contact.seam_a.shape or not np.isfinite(image).all():
        raise ValueError("Pass a finite image aligned to contact.crop")
    values = {name: float(np.mean(image[getattr(contact, name)], dtype=np.float64))
              for name in ("seam_a", "seam_b", "flank_a", "flank_b")}
    values["seam"] = (values["seam_a"] + values["seam_b"]) / 2
    values["flank"] = (values["flank_a"] + values["flank_b"]) / 2
    values["gap"] = values["flank"] - values["seam"]
    values["remote"] = float(np.mean(image[contact.remote], dtype=np.float64)) if contact.remote.any() else None
    return values
