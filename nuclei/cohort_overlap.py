"""Screen for exact and transformed whole-field duplicates before external inference."""

import argparse
import csv
import hashlib
from collections import Counter
from pathlib import Path
from shutil import copyfile

import numpy as np
from PIL import Image

from .data import read_manifest as bbbc_manifest
from .kromp_data import AUDIT_FILES, read_fluorescence, read_manifest as kromp_manifest
from .study import write_json


def signature(path):
    pixels = read_fluorescence(path)
    if pixels.ndim != 2 or not np.isfinite(pixels).all():
        raise ValueError(f"Expected a finite grayscale field at {path}")
    raw = np.ascontiguousarray(pixels, dtype="<f4")
    sha = hashlib.sha256(str(raw.shape).encode() + raw.tobytes()).hexdigest()
    versions = []
    # Rotate at native resolution. Resampling first can shift thumbnail bin edges
    # under reflection when the original dimensions are not multiples of 32.
    for reflected in (raw, raw[:, ::-1]):
        for k in range(4):
            oriented = np.rot90(reflected, k)
            thumb = np.array(Image.fromarray(oriented).resize((32, 32), Image.Resampling.BOX), dtype=np.float64)
            thumb -= thumb.mean()
            magnitude = np.linalg.norm(thumb)
            if magnitude:
                thumb /= magnitude
            versions.append(thumb.ravel())
    return sha, np.stack(versions)


def audit(bbbc, kromp, out):
    fields = [("BBBC039", f) for f in bbbc_manifest(bbbc)] + [("Kromp", f) for f in kromp_manifest(kromp)]
    signatures = [signature(f.image) for _, f in fields]
    views = np.stack([v for _, v in signatures])
    similarities = (views.reshape(-1, 1024) @ views[:, 0].T).reshape(len(fields), 8, len(fields)).max(axis=1)
    counts, maxima, flagged, nearest = Counter(), {}, [], {}
    for i, (left_data, left) in enumerate(fields):
        for j in range(i + 1, len(fields)):
            right_data, right = fields[j]
            if right_data == left_data == "BBBC039":
                continue
            category = ("cross_dataset" if left_data != right_data else
                        "kromp_cross_split" if left.split != right.split else "kromp_same_split")
            score = float(similarities[i, j])
            same = signatures[i][0] == signatures[j][0]
            counts[category] += 1
            row = {"comparison": category, "dataset_1": left_data, "field_1": left.id, "split_1": left.split,
                   "dataset_2": right_data, "field_2": right.id, "split_2": right.split,
                   "pixel_hash_equal": same, "max_thumbnail_correlation": score}
            if score > maxima.get(category, -2.0):
                maxima[category] = score
                nearest[category] = row
            if same or score >= 0.98:
                flagged.append(row)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("manifest.csv", "provenance.json", *AUDIT_FILES):
        copyfile(kromp / name, out / name)
    header = list(next(iter(nearest.values())))
    for name, values in (("flags.csv", flagged), ("nearest.csv", nearest.values())):
        with (out / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=header, lineterminator="\n")
            writer.writeheader()
            writer.writerows(values)
    write_json(out / "overlap.json", {
        "fields": dict(Counter(ds for ds, _ in fields)), "compared_pairs": dict(counts),
        "threshold": 0.98, "flagged_pairs": len(flagged), "max_thumbnail_correlations": maxima,
        "method": "Hash full image shape and float32 pixel values; screen normalized 32 by 32 area thumbnails "
                  "under eight rotations/reflections. Cropped subfields and unknown biological identities "
                  "can escape this whole-field check.",
    })
    print(f"Compared {sum(counts.values())} pairs, flagged {len(flagged)} whole-field matches")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--bbbc", type=Path, default=Path("data/bbbc039"))
    cli.add_argument("--kromp", type=Path, default=Path("data/kromp"))
    cli.add_argument("--out", type=Path, default=Path("results/kromp_comparison/cohort"))
    args = cli.parse_args()
    audit(args.bbbc, args.kromp, args.out)
