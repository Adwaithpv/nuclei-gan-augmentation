"""Instance and foreground metrics for a single, complete microscope field."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching


def _index_labels(mask):
    """Map observed foreground IDs to consecutive indices, preserving original IDs."""
    if mask.ndim != 2 or mask.size == 0 or mask.dtype.kind not in "uib" or mask.min() < 0:
        raise ValueError("Expected a nonempty 2D array of nonnegative integer instance IDs")
    # Bincount is cheaper for ordinary label images. Sparse IDs may be arbitrarily large.
    if int(mask.max()) <= mask.size:
        counts = np.bincount(mask.ravel().astype(np.intp, copy=False))
        ids = np.flatnonzero(counts[1:]) + 1
        lookup = np.zeros(len(counts), dtype=np.intp)
        lookup[ids] = np.arange(1, len(ids) + 1)
        return ids, counts[ids], lookup[mask.astype(np.intp, copy=False)]
    ids, compact, counts = np.unique(mask, return_inverse=True, return_counts=True)
    background = int(ids[0] == 0)
    return ids[background:], counts[background:], compact.reshape(mask.shape) + 1 - background


@dataclass
class Overlaps:
    reference_ids: np.ndarray
    predicted_ids: np.ndarray
    reference_areas: np.ndarray
    predicted_areas: np.ndarray
    rows: np.ndarray
    columns: np.ndarray
    intersections: np.ndarray

    def matches(self, threshold):
        """Maximum-cardinality one-to-one pairing of edges at or above threshold."""
        union = self.reference_areas[self.rows] + self.predicted_areas[self.columns] - self.intersections
        accepted = self.intersections >= threshold * union
        if not accepted.any():
            empty = np.array([], dtype=np.intp)
            return empty, empty
        rows, columns = self.rows[accepted], self.columns[accepted]
        graph = csr_matrix(
            (np.ones(len(rows), dtype=np.int8), (rows, columns)),
            shape=(len(self.reference_ids), len(self.predicted_ids)),
        )
        partners = maximum_bipartite_matching(graph, perm_type="column")
        found = np.flatnonzero(partners >= 0)
        return found, partners[found]

    def errors(self):
        """Return original labels of merged predictions and split references."""
        # Half-coverage rules suppress incidental one-pixel contacts at crowded edges.
        covered_refs = self.intersections * 2 >= self.reference_areas[self.rows]
        covered_preds = self.intersections * 2 >= self.predicted_areas[self.columns]
        merges = np.flatnonzero(np.bincount(self.columns[covered_refs]) >= 2)
        splits = np.flatnonzero(np.bincount(self.rows[covered_preds]) >= 2)
        return self.predicted_ids[merges], self.reference_ids[splits]


def instance_overlaps(reference, prediction):
    reference = np.asarray(reference)
    prediction = np.asarray(prediction)
    if reference.shape != prediction.shape:
        raise ValueError("Reference and prediction must cover the same field")
    ref_ids, ref_areas, ref_labels = _index_labels(reference)
    pred_ids, pred_areas, pred_labels = _index_labels(prediction)
    common = (ref_labels > 0) & (pred_labels > 0)
    n_pred = max(len(pred_ids), 1)
    keys = (ref_labels[common] - 1) * n_pred + pred_labels[common] - 1
    # Only observed pairs need to be represented, even for fragmented predictions.
    edges, intersections = np.unique(keys, return_counts=True)
    rows, columns = np.divmod(edges, n_pred)
    return Overlaps(ref_ids, pred_ids, ref_areas, pred_areas, rows, columns, intersections)


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else 1.0


def field_metrics(reference, prediction):
    """JSON-safe scores and sufficient statistics at inclusive IoU 0.50 and 0.75."""
    overlaps = instance_overlaps(reference, prediction)
    ref, pred = overlaps.matches(0.50)
    ref_75, _ = overlaps.matches(0.75)
    merges, splits = overlaps.errors()
    n_true, n_pred = len(overlaps.reference_ids), len(overlaps.predicted_ids)
    absolute_area_error = np.abs(overlaps.reference_areas[ref] - overlaps.predicted_areas[pred])
    tp = len(ref)
    common = int(overlaps.intersections.sum())
    true_pixels = int(overlaps.reference_areas.sum())
    predicted_pixels = int(overlaps.predicted_areas.sum())
    return {
        "n_true": n_true, "n_pred": n_pred, "n_pixels": int(np.size(reference)),
        "tp": tp, "fp": n_pred - tp, "fn": n_true - tp, "tp_75": len(ref_75),
        "instance_f1": _ratio(2 * tp, n_true + n_pred),
        "instance_f1_75": _ratio(2 * len(ref_75), n_true + n_pred),
        "recall": tp / n_true if n_true else None,
        "count_abs_error": abs(n_true - n_pred), "merges": len(merges), "splits": len(splits),
        "area_abs_error_sum": int(absolute_area_error.sum()),
        "matched_area_mae_px": float(absolute_area_error.mean()) if tp else None,
        "true_pixels": true_pixels, "predicted_pixels": predicted_pixels, "intersection_pixels": common,
        "pixel_dice": _ratio(2 * common, true_pixels + predicted_pixels),
        "pixel_iou": _ratio(common, true_pixels + predicted_pixels - common),
    }


def aggregate_fields(rows):
    """Pool TP/FP/FN across fields and weight each field equally for count error."""
    rows = list(rows)
    if not rows:
        raise ValueError("At least one evaluated field is required")

    def total(key):
        return sum(row[key] for row in rows)

    tp, n_true, n_pred = total("tp"), total("n_true"), total("n_pred")
    common = total("intersection_pixels")
    combined = total("true_pixels") + total("predicted_pixels")
    return {
        "n_fields": len(rows), "n_true": n_true, "n_pred": n_pred, "tp": tp,
        "fp": n_pred - tp, "fn": n_true - tp,
        "instance_f1": _ratio(2 * tp, n_true + n_pred),
        "instance_f1_75": _ratio(2 * total("tp_75"), n_true + n_pred),
        "count_mae": total("count_abs_error") / len(rows),
        "recall": tp / n_true if n_true else None,
        "matched_area_mae_px": total("area_abs_error_sum") / tp if tp else None,
        "merges_per_field": total("merges") / len(rows),
        "splits_per_field": total("splits") / len(rows),
        "pixel_dice": _ratio(2 * common, combined),
        "pixel_iou": _ratio(common, combined - common),
    }
