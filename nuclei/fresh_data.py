"""Prepare the Bilkent extended fluorescent nuclear instance benchmark and audit its provenance."""

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
from io import BytesIO, StringIO
import json
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from PIL import Image

from .cohort_overlap import signature
from .data import _atomic_write, _sha256, normalize_image, read_manifest as bbbc_manifest
from .kromp_data import read_manifest as kromp_manifest


SOURCE = "https://www.cs.bilkent.edu.tr/~gunduz/downloads/NucleusSegData/"
ARCHIVE_NAME = "NucleusSegDataExtended.zip"
SHA256 = "31c382666dd8b6d4f5989c468998e932bb38bd5288d8ae37317baa94fbdff111"
FOLDERS = {"HepG2TestSet": ("test", "HepG2"), "Huh7TestSet": ("test", "Huh7"),
           "TrainingSet": ("train", "unspecified")}


@dataclass(frozen=True)
class FreshField:
    id: str
    split: str
    group: str
    image: Path
    mask: Path
    image_sha256: str
    mask_sha256: str
    source_jpeg_sha256: str
    source_gold_sha256: str


def decode_gold(data):
    """Decode the publisher's row-major ASCII instance raster with its H W header."""
    height, width, *extra = map(int, data.split(b"\n", 1)[0].split())
    if extra or min(height, width) < 1:
        raise ValueError("Invalid .gold dimensions")
    values = np.fromstring(data.split(b"\n", 1)[1].decode("ascii"), sep=" ", dtype=np.int32)
    if len(values) != height * width or values.min() < 0 or values.max() > 65535:
        raise ValueError("Invalid .gold instance label matrix")
    return values.reshape(height, width).astype(np.uint16)


def _png(array):
    with BytesIO() as stream:
        Image.fromarray(array).save(stream, format="PNG", compress_level=1)
        return stream.getvalue()


def _csv(path, records):
    text = StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=records[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    _atomic_write(path, text.getvalue().encode("utf-8"))


def _json(path, value):
    _atomic_write(path, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def _archive(root, download):
    folder = root / "archives"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ARCHIVE_NAME
    if path.is_file() and _sha256(path) == SHA256:
        return path
    if not download:
        raise ValueError(f"Provide the original {path} with SHA-256 {SHA256}")
    with NamedTemporaryFile(dir=folder, delete=False) as f:
        tmp = Path(f.name)
    try:
        with urlopen(SOURCE + ARCHIVE_NAME, timeout=90) as src, tmp.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        if _sha256(tmp) != SHA256:
            raise ValueError("Bilkent release hash mismatch")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def prepare(root, download=True):
    root = Path(root)
    archive = _archive(root, download)
    for folder in ("images", "instances"):
        (root / folder).mkdir(exist_ok=True)
    records = []
    with ZipFile(archive) as z:
        for path in sorted(z.namelist()):
            parts = path.split("/")
            if len(parts) != 3 or parts[0] != "NucleusSegDataExtended" or not path.endswith(".gold"):
                continue
            split, group = FOLDERS[parts[1]]
            ident = Path(parts[2]).stem
            gold = z.read(path)
            jpeg = z.read(path[:-5] + ".jpg")
            labels = decode_gold(gold)
            with Image.open(BytesIO(jpeg)) as photo:
                if photo.mode != "RGB" or photo.size[::-1] != labels.shape:
                    raise ValueError(f"Expected a same-size RGB fluorescence image and mask for {ident}")
                blue = np.asarray(photo)[..., 2]
            record = {"id": ident, "split": split, "group": group, "image": f"images/{ident}.png",
                      "mask": f"instances/{ident}.png"}
            for key, arr in (("image", blue), ("mask", labels)):
                data = _png(arr)
                _atomic_write(root / record[key], data)
                record[key + "_sha256"] = hashlib.sha256(data).hexdigest()
            record["source_jpeg_sha256"] = hashlib.sha256(jpeg).hexdigest()
            record["source_gold_sha256"] = hashlib.sha256(gold).hexdigest()
            records.append(record)
    sizes = Counter((r["split"], r["group"]) for r in records)
    if sizes != {("train", "unspecified"): 25, ("test", "Huh7"): 11, ("test", "HepG2"): 25}:
        raise ValueError("Bilkent extended split counts differ from the source")
    _csv(root / "manifest.csv", records)
    _json(root / "provenance.json", {
        "collection": "Bilkent NucleusSegData extended edition", "source": SOURCE,
        "archive_url": SOURCE + ARCHIVE_NAME, "archive_sha256": SHA256, "manifest_sha256": _sha256(root / "manifest.csv"),
        "license_and_access": "Publicly downloadable for research purposes only. Authors request citation. "
                              "Original archive is not redistributed by this project.",
        "publications": ["https://doi.org/10.1002/cyto.a.23594", "https://pubmed.ncbi.nlm.nih.gov/23549886/"],
        "imaging": "Hoechst 33258 nuclear fluorescence, 20x objective, RGB JPEG release. "
                   "Extract the native blue channel identically for every field; apply the original "
                   "BBBC039 per-field normalization. No test-dependent channel selection.",
        "labels": "The .gold file is a full H W integer label matrix. Preserve positive IDs and zero background "
                  "without dilation, interpolation, gap closing or relabeling. Dimensions are native pixels.",
        "splits": "Exactly one extended release. The two official test folders identify Huh7 and HepG2. "
                  "The training folder does not identify per-field cell line. No acquisition batch or donor IDs.",
        "known_limitations": "Two cell lines and unknown replicate structure limit independent inference. "
                             "No physical pixel calibration supplied. HepG2 cultures can grow in overlapping layers.",
    })
    return root / "manifest.csv"


def read_manifest(root):
    root = Path(root)
    with (root / "manifest.csv").open(encoding="utf-8", newline="") as f:
        records = [FreshField(**{**r, "image": root / r["image"], "mask": root / r["mask"]}) for r in csv.DictReader(f)]
    if len(records) != len({r.id for r in records}):
        raise ValueError("Repeated Bilkent field")
    return records


def load_field(field):
    with Image.open(field.image) as photo, Image.open(field.mask) as mask:
        img = normalize_image(np.asarray(photo))
        labels = np.array(mask, dtype=np.int32)
    if labels.shape != img.shape or labels.min() < 0:
        raise ValueError(f"Invalid Bilkent pair {field.id}")
    return img, labels


def census(mask):
    edge = set(np.concatenate((mask[0], mask[-1], mask[:, 0], mask[:, -1])))
    observed = set(np.unique(mask)) - {0}
    pairs = set()
    for a, b in ((mask[1:], mask[:-1]), (mask[:, 1:], mask[:, :-1])):
        adj = (a != b) & (a > 0) & (b > 0)
        pairs.update(tuple(sorted((int(x), int(y)))) for x, y in zip(a[adj], b[adj]))
    eligible = [p for p in pairs if p[0] not in edge and p[1] not in edge]
    return {"nuclei": len(observed), "visible": len(observed - edge), "pairs_all": len(pairs),
            "pairs": len(eligible), "isolated": len(observed - edge - {i for p in pairs for i in p})}


def audit(data, bbbc, kromp, output):
    data, output = Path(data), Path(output)
    fields = read_manifest(data)
    output.mkdir(parents=True, exist_ok=True)
    for name in ("manifest.csv", "provenance.json"):
        _atomic_write(output / name, (data / name).read_bytes())
    field_counts = []
    for field in fields:
        if any(_sha256(p) != expected for p, expected in [(field.image, field.image_sha256), (field.mask, field.mask_sha256)]):
            raise ValueError(f"Prepared field hash mismatch {field.id}")
        with Image.open(field.mask) as raw:
            counts = census(np.asarray(raw))
        field_counts.append(dict(field_id=field.id, split=field.split, group=field.group, **counts))
    _csv(output / "fields.csv", field_counts)
    totals = {}
    for split, group in FOLDERS.values():
        selected = [row for row in field_counts if row["split"] == split and row["group"] == group]
        totals[f"{split}/{group}"] = {"fields": len(selected), "fields_with_pairs": sum(r["pairs"] > 0 for r in selected),
                                    **{k:sum(r[k] for r in selected) for k in ("nuclei", "visible", "pairs_all", "pairs", "isolated")}}
    if [totals[k]["nuclei"] for k in ("train/unspecified", "test/Huh7", "test/HepG2")] != [1126, 891, 1312]:
        raise ValueError("Decoded nuclear counts disagree with publisher's counts")
    _json(output / "cohort.json", {"source": SOURCE, "archive_sha256": SHA256,
          "manifest_sha256": _sha256(data / "manifest.csv"), "provenance_sha256": _sha256(data / "provenance.json"),
          "fields_csv_sha256": _sha256(output / "fields.csv"), "strata": totals,
          "eligibility": "Unique shared horizontal/vertical edges between nonzero full instances. "
                         "Exclude any pair with an image-edge instance. No synthetic gap bridging."})
    bank = ([("Bilkent", f) for f in fields] + [("BBBC039", f) for f in bbbc_manifest(bbbc)]
            + [("Kromp", f) for f in kromp_manifest(kromp)])
    signatures = [signature(f.image) for _, f in bank]
    views = np.stack([v for _, v in signatures])
    # A Bilkent field is the left-hand input for every comparison.
    scores = (views[:len(fields)].reshape(-1, 1024) @ views[:, 0].T).reshape(len(fields), 8, len(bank)).max(axis=1)
    flags, nearest, compared = [], {}, Counter()
    for i, left in enumerate(fields):
        for j in range(i + 1, len(bank)):
            ds, right = bank[j]
            which = ("bilkent_cross_split" if left.split != right.split else "bilkent_same_split") if ds == "Bilkent" else f"bilkent_vs_{ds.lower()}"
            compared[which] += 1
            corr = float(scores[i, j])
            exact = signatures[i][0] == signatures[j][0]
            record = dict(comparison=which, dataset_1="Bilkent", field_1=left.id, split_1=left.split,
                          dataset_2=ds, field_2=right.id, split_2=right.split, pixel_hash_equal=exact,
                          max_thumbnail_correlation=corr)
            if which not in nearest or nearest[which]["max_thumbnail_correlation"] < corr:
                nearest[which] = record
            if exact or corr >= .98:
                flags.append(record)
    _csv(output / "nearest.csv", list(nearest.values()))
    if flags:
        _csv(output / "flags.csv", flags)
    else:
        _atomic_write(output / "flags.csv", (",".join(next(iter(nearest.values())).keys()) + "\n").encode())
    _json(output / "overlap.json", {"fields": dict(Counter(name for name, _ in bank)), "compared_pairs": dict(compared),
          "threshold": .98, "flagged_pairs": len(flags),
          "max_thumbnail_correlations": {k: v["max_thumbnail_correlation"] for k,v in nearest.items()},
          "algorithm": "Raw decoded channel and dimensions SHA-256 plus maximum normalized 32x32 thumbnail "
                       "correlation across eight orientations. Screened each Bilkent pair and every "
                       "Bilkent field versus all 200 BBBC039 and 79 Kromp fields. Cropped duplicates and unknown "
                       "biological identities can escape a whole-field pixel audit."})
    return output / "cohort.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/fresh"))
    parser.add_argument("--bbbc", type=Path, default=Path("data/bbbc039"))
    parser.add_argument("--kromp", type=Path, default=Path("data/kromp"))
    parser.add_argument("--out", type=Path, default=Path("results/weak_transfer/cohort"))
    parser.add_argument("--offline", action="store_true", help="Use the previously downloaded archive")
    args = parser.parse_args()
    prepare(args.data, download=not args.offline)
    print(audit(args.data, args.bbbc, args.kromp, args.out))
