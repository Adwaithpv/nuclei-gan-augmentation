"""Prepare the publisher-defined Aitslab_bioimaging1 test cohort and its reference-only audit."""

import argparse
from collections import Counter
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
from skimage.measure import label

from .cohort_overlap import signature
from .data import _atomic_write, _sha256, normalize_image, read_manifest as bbbc_manifest
from .fresh_data import _csv, _json, _png, census, read_manifest as bilkent_manifest
from .kromp_data import read_manifest as kromp_manifest


SOURCE = "https://doi.org/10.5281/zenodo.6657260"
PAPER = "https://pmc.ncbi.nlm.nih.gov/articles/PMC9727632/"
ARCHIVE = "test_nuclei.zip"
URL = "https://zenodo.org/api/records/6657260/files/test_nuclei.zip/content"
MD5 = "a12fccb5b461151e49d074a2c4138a05"
SHA256 = "377dc719c4eaf9bfa30273f7e3a4042d98dbbfc4a1c4af2a467879237bff592f"
INCLUSION = {
    "dataset": "Aitslab_bioimaging1", "record": SOURCE, "source_paper": PAPER, "archive": ARCHIVE, "publisher_md5": MD5,
    "population": "All 10 fields in the publisher's test archive. Keep every field independent of reference contact density or model output. No sampling of the training or development archives.",
    "instance_unit": "One RGB color per labelled nuclear object on black background. The annotation class includes nuclei, micronuclei and nuclear fragments. Retain multipart support and all native pixels.",
    "image": "Use the released grayscale PNG on which the CVAT polygons were drawn, at native dimensions.",
    "group": "Acquisition plate ID from the filename, with well and within-well position recorded as metadata. These are plate clusters from a single modified U2OS RNAi screen.",
    "contacts": "Distinct horizontal or vertical contact between native positive instance IDs. Exclude pairs containing a border-touching object. Document zero denominators without replacing fields or joining gaps.",
    "overlap": "Screen all 10 test images against one another and all previously used BBBC039, Kromp and Bilkent fields. Flag equal full-field pixel hashes or maximum 32-by-32 thumbnail correlation at or above 0.98 under all eight rotations/reflections.",
}


@dataclass(frozen=True)
class RefinementField:
    id: str
    split: str
    group: str
    well: str
    position: str
    image: Path
    image_sha256: str
    source_c01: Path
    source_c01_sha256: str
    source_annotation: Path
    source_annotation_sha256: str
    mask: Path
    mask_sha256: str


def decode_rgb(rgb):
    """Return one stable ID per distinct RGB color, retaining its entire native support."""
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected an 8-bit-per-channel RGB annotation")
    channels = rgb.astype(np.uint32)
    packed = (channels[..., 0] << 16) | (channels[..., 1] << 8) | channels[..., 2]
    colors, inverse = np.unique(packed, return_inverse=True)
    if not len(colors) or colors[0] != 0 or len(colors) > 65536:
        raise ValueError("Expected black background and at most 65,535 positive instance colors")
    return inverse.reshape(packed.shape).astype(np.uint16), colors


def _archive(root, download):
    path = root / "archives" / ARCHIVE
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and _sha256(path) == SHA256:
        return path
    if not download:
        raise ValueError(f"Missing or incorrect Aitslab archive: {path}; expected SHA-256 {SHA256}")
    with NamedTemporaryFile(dir=path.parent, delete=False, suffix=".part") as tmp:
        candidate = Path(tmp.name)
    try:
        with urlopen(URL, timeout=120) as response, candidate.open("wb") as target:
            shutil.copyfileobj(response, target)
        with candidate.open("rb") as f:
            publisher_md5 = hashlib.file_digest(f, "md5").hexdigest()
        if publisher_md5 != MD5 or _sha256(candidate) != SHA256:
            raise ValueError("Aitslab archive checksum differs from the verified Zenodo release")
        candidate.replace(path)
    finally:
        candidate.unlink(missing_ok=True)
    return path


def prepare(root, download=True):
    root = Path(root)
    archive = _archive(root, download)
    for folder in ("test_nuclei/images", "test_nuclei/annotations", "instances"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    manifest, objects = [], []
    with ZipFile(archive) as z:
        files = {name for name in z.namelist() if not name.endswith("/")}
        names = sorted(Path(n).stem for n in files if n.startswith("test_nuclei/images/") and n.endswith(".png"))
        if len(names) != 10:
            raise ValueError("The official Aitslab test split must contain 10 images")
        expected = set()
        for name in names:
            match = re.fullmatch(r"MFGTMPcx7_(\d{12})_([A-P]\d{2})f(\d{2})d0", name)
            if not match:
                raise ValueError(f"Could not recover plate, well and position from {name}")
            plate, well, position = match.groups()
            record = dict(id=name, split="test", group=plate, well=well, position=position)
            for key, path in (("image", f"test_nuclei/images/{name}.png"), ("source_c01", f"test_nuclei/images/{name}.C01"),
                              ("source_annotation", f"test_nuclei/annotations/{name}_objects.png")):
                payload = z.read(path)
                record[key] = path
                record[key + "_sha256"] = hashlib.sha256(payload).hexdigest()
                _atomic_write(root / path, payload)
                expected.add(path)
            with Image.open(root / record["source_annotation"]) as annotation, Image.open(root / record["image"]) as image:
                if annotation.mode != "RGB" or image.mode != "L" or annotation.size != image.size:
                    raise ValueError(f"Unexpected annotation or image channels/dimensions in {name}")
                mask, colors = decode_rgb(np.asarray(annotation))
            record["mask"] = f"instances/{name}.png"
            data = _png(mask)
            record["mask_sha256"] = hashlib.sha256(data).hexdigest()
            _atomic_write(root / record["mask"], data)
            components = label(mask, connectivity=2, background=0)
            values, first = np.unique(components, return_index=True)
            n_components = np.bincount(mask.ravel()[first[values > 0]], minlength=len(colors))
            areas = np.bincount(mask.ravel(), minlength=len(colors))
            for i, color in enumerate(colors[1:], 1):
                objects.append(dict(field_id=name, instance_id=i, source_rgb_hex=f"{color:06x}",
                                    pixels=int(areas[i]), components_8=int(n_components[i])))
            manifest.append(record)
        if expected != files:
            raise ValueError("Aitslab test archive contains unpaired or unexpected members")
    _csv(root / "manifest.csv", manifest)
    _csv(root / "objects.csv", objects)
    _json(root / "inclusion.json", INCLUSION)
    _json(root / "provenance.json", {
        "dataset": "Aitslab_bioimaging1", "authors": ["Malou Arvidsson", "Salma Kazemi Rashed", "Sonja Aits"],
        "record": SOURCE, "source_paper": PAPER, "archive_url": URL, "archive_md5": MD5, "archive_sha256": SHA256,
        "license": "CC BY 4.0", "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "manifest_sha256": _sha256(root / "manifest.csv"), "object_map_sha256": _sha256(root / "objects.csv"),
        "inclusion_sha256": _sha256(root / "inclusion.json"),
        "acquisition": "RNAi screening of modified U2OS in 384-well plates in Melbourne. Hoechst 33342, blue fluorescence "
                       "channel, 20x Thermo Fisher CellInsight CX7. Plate, well and image position from publisher filenames. "
                       "Aitslab and BBBC039 share U2OS cell lineage; the acquisition and labeling projects are independent.",
        "annotation": "Full-field CVAT polygons drawn by one trained annotator and checked by a biomedical expert. "
                      "The publisher's 24-bit RGB exports give each visible object a different color, including micronuclei "
                      "and nuclear fragments. Decode nonblack colors in ascending packed RGB order, preserving support. "
                      "The source grayscale PNGs are the normalized images annotated by the authors. Project percentile "
                      "normalization is applied to those images when loaded. The .C01 microscope files are retained.",
        "groups": "Plate IDs are identifiable acquisition clusters. Distinct plates share the screen, cell line, system, and "
                  "annotation workflow. They are not independent laboratories or biological donors.",
    })
    return root / "manifest.csv"


def read_manifest(root):
    root = Path(root)
    with (root / "manifest.csv").open(encoding="utf-8", newline="") as f:
        records = []
        for r in csv.DictReader(f):
            for k in ("image", "mask", "source_c01", "source_annotation"):
                r[k] = root / r[k]
            records.append(RefinementField(**r))
    if len(records) != 10 or len({f.id for f in records}) != 10 or any(f.split != "test" for f in records):
        raise ValueError("Expected all 10 unique official test fields")
    return records


def load_field(field):
    with Image.open(field.image) as raw, Image.open(field.mask) as reference:
        image = np.asarray(raw)
        mask = np.asarray(reference)
        if raw.mode != "L" or mask.ndim != 2 or mask.shape != image.shape or mask.dtype.kind not in "ui":
            raise ValueError(f"Invalid Aitslab field: {field.id}")
        return normalize_image(image), mask.astype(np.int32)


def _overlap(fields, previous, output):
    bank = [("Aitslab", f) for f in fields] + previous
    signatures = [signature(f.image) for _, f in bank]
    thumbnails = np.stack([v for _, v in signatures])
    similarities = (thumbnails[:len(fields)].reshape(-1, 1024) @ thumbnails[:, 0].T).reshape(len(fields), 8, len(bank)).max(axis=1)
    counts, nearest, flags = Counter(), {}, []
    for i, left in enumerate(fields):
        for j in range(i + 1, len(bank)):
            dataset, right = bank[j]
            counts[dataset] += 1
            exact = signatures[i][0] == signatures[j][0]
            score = float(similarities[i, j])
            row = dict(dataset_1="Aitslab", field_1=left.id, dataset_2=dataset, field_2=right.id,
                       pixel_hash_equal=exact, max_thumbnail_correlation=score)
            if dataset not in nearest or score > nearest[dataset]["max_thumbnail_correlation"]:
                nearest[dataset] = row
            if exact or score >= 0.98:
                flags.append(row)
    _csv(output / "nearest.csv", list(nearest.values()))
    if flags:
        _csv(output / "flags.csv", flags)
    else:
        _atomic_write(output / "flags.csv", (",".join(next(iter(nearest.values()))) + "\n").encode())
    _json(output / "overlap.json", {
        "fields": dict(Counter(ds for ds, _ in bank)), "compared_pairs": dict(counts), "flagged_pairs": len(flags),
        "threshold": 0.98, "max_thumbnail_correlations": {k: r["max_thumbnail_correlation"] for k, r in nearest.items()},
        "method": "Hash native grayscale dimensions and float32 pixel values. Compute maximum normalized 32-by-32 "
                  "thumbnail correlation across 8 rotations/reflections. Whole-field screening can miss cropped images.",
    })


def audit(data, bbbc, kromp, bilkent, output):
    data, output = Path(data), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    fields = read_manifest(data)
    inventory = []
    for f in fields:
        for name in ("image", "mask", "source_annotation", "source_c01"):
            if _sha256(getattr(f, name)) != getattr(f, name + "_sha256"):
                raise ValueError(f"Aitslab field {f.id} {name} checksum mismatch")
        with Image.open(f.mask) as reference:
            inventory.append(dict(field_id=f.id, split=f.split, group=f.group, well=f.well, position=f.position,
                                  **census(np.asarray(reference))))
    _csv(output / "fields.csv", inventory)
    for name in ("manifest.csv", "provenance.json", "inclusion.json", "objects.csv"):
        _atomic_write(output / name, (data / name).read_bytes())
    previous = ([("BBBC039", f) for f in bbbc_manifest(bbbc)] + [("Kromp", f) for f in kromp_manifest(kromp)]
                + [("Bilkent", f) for f in bilkent_manifest(bilkent)])
    _overlap(fields, previous, output)
    groups = sorted({f.group for f in fields})
    strata = {}
    for group in groups:
        selected = [r for r in inventory if r["group"] == group]
        strata[group] = {"fields": len(selected), "fields_with_pairs": sum(r["pairs"] > 0 for r in selected),
                         **{key: sum(r[key] for r in selected) for key in ("nuclei", "visible", "pairs_all", "pairs", "isolated")}}
    _json(output / "cohort.json", {
        "dataset": "Aitslab_bioimaging1", "source": SOURCE, "archive_sha256": SHA256,
        "manifest_sha256": _sha256(data / "manifest.csv"), "provenance_sha256": _sha256(data / "provenance.json"),
        "inclusion_sha256": _sha256(data / "inclusion.json"), "fields_csv_sha256": _sha256(output / "fields.csv"),
        "object_map_sha256": _sha256(data / "objects.csv"), "overlap_sha256": _sha256(output / "overlap.json"),
        "strata": strata, "fields": len(fields), "groups": len(groups),
        "fields_with_pairs": sum(r["pairs"] > 0 for r in inventory),
        "totals": {k: sum(r[k] for r in inventory) for k in ("nuclei", "visible", "pairs_all", "pairs", "isolated")},
        "eligibility": INCLUSION["contacts"], "prior_manifest_sha256": {
            name: _sha256(Path(root) / "manifest.csv") for name, root in (("BBBC039", bbbc), ("Kromp", kromp), ("Bilkent", bilkent))},
    })
    return output / "cohort.json"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data/refinement"))
    cli.add_argument("--out", type=Path, default=Path("results/contact_refinement/cohort"))
    cli.add_argument("--bbbc", type=Path, default=Path("data/bbbc039"))
    cli.add_argument("--kromp", type=Path, default=Path("data/kromp"))
    cli.add_argument("--bilkent", type=Path, default=Path("data/fresh"))
    cli.add_argument("--offline", action="store_true", help="Use the original local test archive")
    args = cli.parse_args()
    prepare(args.data, download=not args.offline)
    print(audit(args.data, args.bbbc, args.kromp, args.bilkent, args.out))
