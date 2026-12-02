"""Prepare the original scored BBBC038 fields. Group attribution uses released references only."""

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import hashlib
from io import BytesIO
from pathlib import Path
import re
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from PIL import Image

from nuclei.data import _atomic_write, _sha256, normalize_image
from nuclei.fresh_data import _csv, _png, census


ARCHIVES = {
    "stage1_test.zip": "c097954151884341448a5c77aab21f581815ad9cad203ff2ff38d6947c9f0733",
    "stage1_solution.csv": "b697d9ae093d72079f45adea7e9823204d3f67dd5ab657f68ce86ab988fc32f9",
    "stage2_test_final.zip": "db2a2d1d7ae98a650a500b2e2c74355813ea887b4c90d5a75052f0deeffc9c6c",
    "stage2_solution_final.csv": "5e2181c10c4567c059f5b02ebe9def3c977ce13a8969762449739b7884c87b42",
    "metadata.xlsx": "3ebf48d0b562a8044854d64b3675cf35d49b6e9e84f34346184236130ac40be9",
    "BBBC018_v1_images.zip": "e2996b78e16de2eff74db649c1fe5335edfd82ded061e7e6afeadf27caa09df1",
}
FILES = {"stage1": ("stage1_test.zip", "stage1_solution.csv", "Public", 65),
         "stage2": ("stage2_test_final.zip", "stage2_solution_final.csv", "Private", 106)}


@dataclass(frozen=True)
class Field:
    id: str
    split: str
    stage: str
    image: Path
    mask: Path
    image_sha256: str
    mask_sha256: str
    source_project: str
    modality: str
    evidence: str
    group: str
    stratum: str
    eligible: bool
    grouping_level: str
    project_shared_across_stages: bool


def read_manifest(root):
    root = Path(root)
    with (root / "manifest.csv").open(encoding="utf-8", newline="") as src:
        fields = []
        for row in csv.DictReader(src):
            for k in ("image", "mask"):
                row[k] = root / row[k]
            for k in ("eligible", "project_shared_across_stages"):
                if row[k] not in {"0", "1"}:
                    raise ValueError(f"Invalid boolean for {k}")
                row[k] = row[k] == "1"
            fields.append(Field(**row))
    if (not fields or len({f.stage for f in fields}) != 1 or len({f.id for f in fields}) != len(fields)
            or len(fields) != FILES[fields[0].stage][3] or any(f.split != "test" for f in fields)):
        raise ValueError("Incomplete or ambiguous BBBC038 held-out cohort")
    return fields


def load_field(field):
    with Image.open(field.image) as im, Image.open(field.mask) as target:
        image = np.asarray(im.convert("L"))
        mask = np.asarray(target)
        if mask.shape != image.shape or mask.dtype.kind not in "iu" or mask.min() < 0:
            raise ValueError(f"Invalid BBBC038 image/mask pairing at {field.id}")
        return normalize_image(image), mask.astype(np.int32)


def source_file(directory, name, download=True):
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / name
    if target.exists() and _sha256(target) == ARCHIVES[name]:
        return target
    if not download:
        raise ValueError(f"Source archive missing/incorrect: {target}")
    collection = "BBBC018" if name.startswith("BBBC018") else "BBBC038"
    url = f"https://data.broadinstitute.org/bbbc/{collection}/{name}"
    with NamedTemporaryFile(dir=folder, suffix=".part", delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        with urlopen(url, timeout=150) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out)
        if _sha256(partial) != ARCHIVES[name]:
            raise ValueError(f"Archive checksum mismatch for {name}")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    return target


def decode_masks(shape, regions):
    h, w = shape
    mask = np.zeros(h*w, dtype=np.uint16)
    for i, region in enumerate(regions, 1):
        if not re.fullmatch(r"[0-9]+(?:\s+[0-9]+)*", region.strip()):
            raise ValueError("Malformed nucleus RLE")
        rle = np.fromstring(region, sep=" ", dtype=np.int64)
        if not len(rle) or len(rle) % 2 or i > 65535:
            raise ValueError("Malformed nucleus RLE")
        for start, length in rle.reshape(-1, 2):
            l, r = int(start)-1, int(start+length)-1
            if l < 0 or r > mask.size or l >= r or mask[l:r].any():
                raise ValueError("Invalid or overlapping labeled pixels in official RLEs")
            mask[l:r] = i
    return mask.reshape(shape, order="F")


def extract(root, stage, archives):
    image_name, annotation_name, usage, expected = FILES[stage]
    for d in ("images", "instances"):
        (root / d).mkdir(parents=True, exist_ok=True)
    annotations = defaultdict(list)
    with (archives / annotation_name).open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["Usage"] == "Ignored":
                continue
            if r["Usage"] != usage:
                raise ValueError(f"Unexpected {stage} annotation usage")
            annotations[r["ImageId"]].append(r)
    if len(annotations) != expected:
        raise ValueError(f"Unexpected number of scored images in {stage}")
    records, stats = [], []
    with ZipFile(archives / image_name) as src:
        members = {Path(n).stem: n for n in src.namelist() if n.endswith(".png")}
        for key, rows in sorted(annotations.items()):
            payload = src.read(members[key])
            with Image.open(BytesIO(payload)) as im:
                raw, rgb = np.asarray(im), np.asarray(im.convert("RGB"))
                h, w = im.height, im.width
            if any((int(r["Height"]), int(r["Width"])) != (h, w) for r in rows):
                raise ValueError(f"Invalid RLE geometry in {key}")
            mask = decode_masks((h, w), (r["EncodedPixels"] for r in rows))
            data = _png(mask)
            rec = dict(id=key, split="test", stage=stage, image=f"images/{key}.png", mask=f"instances/{key}.png",
                       image_sha256=hashlib.sha256(payload).hexdigest(), mask_sha256=hashlib.sha256(data).hexdigest())
            for path, contents, expected_digest in ((root / rec["image"], payload, rec["image_sha256"]),
                                                      (root / rec["mask"], data, rec["mask_sha256"])):
                if not path.exists() or _sha256(path) != expected_digest:
                    _atomic_write(path, contents)
            records.append(rec)
            # Reproduce Caicedo et al.'s published code literally, including alpha in any RGBA file
            # and multiplying foreground/background by zero outside each support before taking means.
            gray = raw.mean(axis=2) if raw.ndim == 3 else raw
            fg = mask > 0
            background = np.where(fg, 0, gray)
            foreground = np.where(fg, gray, 0)
            snr = abs(foreground.mean()-background.mean()) / background.std()
            cr = foreground.mean()/background.mean()
            stats.append(dict(field_id=key, h=h, w=w, achromatic=int(np.array_equal(rgb[:,:,0],rgb[:,:,1]) and
                              np.array_equal(rgb[:,:,1],rgb[:,:,2])), avg_object_size=float(fg.sum()/len(rows)),
                              snr=float(snr), contrast_ratio=float(cr), **census(mask)))
    _csv(root / "native_fields.csv", records)
    _csv(root / "native_stats.csv", stats)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data/external/bbbc038"))
    cli.add_argument("--out", type=Path, default=Path("results/bbbc038_provenance"))
    cli.add_argument("--offline", action="store_true")
    args = cli.parse_args()
    for name in ARCHIVES:
        source_file(args.data / "archives", name, not args.offline)
    for stage in FILES:
        extract(args.data if stage == "stage1" else args.data / stage, stage, args.data / "archives")
    from research.bbbc038_source_matching import prepare_cohorts
    prepare_cohorts(args.data, args.out)


if __name__ == "__main__":
    main()
