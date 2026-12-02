"""Search for shared image content across BBBC038 and the four earlier datasets."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def fields(root):
    folders = {"BBBC039": "bbbc039", "Bilkent": "fresh", "Kromp": "kromp", "Aitslab": "refinement",
               "stage1": "external/bbbc038", "stage2": "external/bbbc038/stage2"}
    result = []
    for group, folder in folders.items():
        base = root / folder
        manifest = "native_fields.csv" if group.startswith("stage") else "manifest.csv"
        with (base / manifest).open(encoding="utf8", newline="") as file:
            for row in sorted(csv.DictReader(file), key=lambda row: row["id"]):
                result.append((group, row["id"], base / row["image"]))
    return result


def gray(path):
    with Image.open(path) as im:
        a = np.asarray(im.convert("L") if len(im.getbands()) > 1 else im, dtype=np.float32)
    low, high = np.percentile(a, [0.2, 99.8])
    return np.ascontiguousarray(np.clip((a - low) * 255 / max(high - low, 1), 0, 255).astype(np.uint8))


def features(img, detector):
    keys, desc = detector.detectAndCompute(img, None)
    coords = np.float32([p.pt for p in keys]).reshape(-1, 2)
    return coords, desc if desc is not None else np.empty((0, 128), np.float32)


def alignment(img, coords, desc, other, other_features):
    other_coords, other_desc = other_features
    if len(desc) < 8 or len(other_desc) < 8:
        return None
    matches = cv2.BFMatcher().knnMatch(desc, other_desc, k=2)
    distinct = {}
    for best, second in matches:
        if best.distance < 0.72 * second.distance:
            if best.trainIdx not in distinct or best.distance < distinct[best.trainIdx].distance:
                distinct[best.trainIdx] = best
    if len(distinct) < 8:
        return None
    pairs = list(distinct.values())
    source = np.float32([coords[m.queryIdx] for m in pairs])
    target = np.float32([other_coords[m.trainIdx] for m in pairs])
    transform, inliers = cv2.estimateAffinePartial2D(target, source, method=cv2.RANSAC,
                                                     ransacReprojThreshold=2.5)
    if transform is None or int(inliers.sum()) < 8:
        return None
    size = img.shape[::-1]
    warped = cv2.warpAffine(other, transform, size)
    support = cv2.warpAffine(np.ones_like(other), transform, size, flags=cv2.INTER_NEAREST).astype(bool)
    if support.sum() < 1024:
        return None
    left, right = img[support], warped[support]
    if left.std() == 0 or right.std() == 0:
        return None
    corr = float(np.corrcoef(left, right)[0, 1])
    return int(inliers.sum()), corr, int(support.sum())


def run(root, out):
    cv2.setNumThreads(2)
    cv2.setRNGSeed(3415)
    inventory = fields(root)
    detector = cv2.SIFT_create(nfeatures=500, contrastThreshold=0.01)
    images = [gray(path) for _, _, path in inventory]
    descriptors = [features(im, detector) for im in images]
    indices = [i for i, (_, d) in enumerate(descriptors) if len(d) >= 8]
    index = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=64))
    index.add([descriptors[i][1] for i in indices])
    index.train()
    stages = [i for i, (group, _, _) in enumerate(inventory) if group.startswith("stage")]
    controls = [next(i for i, (g, _, _) in enumerate(inventory) if g == group)
                for group in dict.fromkeys(g for g, _, _ in inventory)]
    flagged, measured_controls = [], []
    for i, control in [(i, True) for i in controls] + [(i, False) for i in stages]:
        group, ident, _ = inventory[i]
        query = images[i]
        if control:
            h, w = query.shape
            patch = query[h//7:5*h//7, w//6:5*w//6]
            query = cv2.resize(np.rot90(patch)[:, ::-1], None, fx=0.8, fy=0.8)
        best = {}
        for flipped in (False, True):
            img = np.ascontiguousarray(query[:, ::-1] if flipped else query)
            coords, desc = (descriptors[i] if not control and not flipped else features(img, detector))
            if len(desc) < 8:
                continue
            candidates = Counter()
            for neighbor in index.knnMatch(desc, k=5):
                candidates.update({indices[m.imgIdx] for m in neighbor if control or indices[m.imgIdx] != i})
            for j, _ in candidates.most_common(12):
                match = alignment(img, coords, desc, images[j], descriptors[j])
                if match and (j not in best or match[1] > best[j][1]):
                    best[j] = match
        for j, (inliers, corr, area) in best.items():
            if (control and i == j) or (not control and corr >= 0.9):
                rec = dict(query_group=group, query_id=ident, found_group=inventory[j][0], found_id=inventory[j][1],
                           inliers=inliers, pixel_correlation=corr, aligned_pixels=area)
                (measured_controls if control else flagged).append(rec)
    out.mkdir(parents=True, exist_ok=True)
    results = {"method": "SIFT with global approximate retrieval, top 12 candidates per orientation, "
               "similarity RANSAC with at least eight inliers and aligned-pixel correlation >=0.90. "
               "Detects many crops, rotations, reflections and isotropic rescales; strongly altered or "
               "small/feature-poor crops, disjoint fields from the same experiment, and donor reuse can escape.",
               "opencv": cv2.__version__, "field_counts": dict(Counter(g for g, _, _ in inventory)),
               "indexable_fields": len(indices), "queried_fields": len(stages), "flags": flagged,
               "controls_planned": len(controls), "control_matches": measured_controls,
               "controls_at_threshold": sum(row["pixel_correlation"] >= 0.9 for row in measured_controls)}
    (out / "crop_audit.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")
    print("Crop screen:", len(flagged), "directed flags;", results["controls_at_threshold"], "/", len(controls),
          "transformed controls detected")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results/bbbc038_provenance"))
    args = parser.parse_args()
    run(args.data, args.out)
