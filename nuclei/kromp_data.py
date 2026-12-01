"""Read the external Kromp et al. nuclear fluorescence collection (S-BSST265)."""

import argparse
import csv
from dataclasses import dataclass
import hashlib
from io import StringIO
import json
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from PIL import Image

from .data import _atomic_write, _sha256, normalize_image


ARCHIVE_URL = "https://ftp.ebi.ac.uk/biostudies/fire/S-BSST/265/S-BSST265/Files/dataset.zip"
ARCHIVE_SHA256 = "8285987ed4d57c46a46a55a33c1c085875ea41f429b59cde31d249741aa07ad1"
PAPER = "https://doi.org/10.1038/s41597-020-00608-w"


@dataclass(frozen=True)
class KrompField:
    id: str
    group: str | None
    source_group: str
    split: str
    image: Path
    mask: Path
    pixel_size_um: float | None
    magnification: str
    preparation: str
    diagnosis: str
    modality: str
    device: str
    software: str
    test_class: str | None
    image_sha256: str
    mask_sha256: str


def read_fluorescence(path: Path) -> np.ndarray:
    """Read one grayscale fluorescence channel, including replicated-RGB exports."""
    with Image.open(path) as source:
        image = np.asarray(source)
        if image.ndim == 3:
            # The archive includes nuclear grayscale images saved as replicated RGB.
            if (source.mode != "RGB" or not np.array_equal(image[..., 0], image[..., 1])
                    or not np.array_equal(image[..., 1], image[..., 2])):
                raise ValueError(f"Ambiguous color channels in {path}")
            image = image[..., 0]
        return image


def load_field(field: KrompField) -> tuple[np.ndarray, np.ndarray]:
    """Use the same whole-field normalization as BBBC039, preserving native resolution."""
    image = read_fluorescence(field.image)
    with Image.open(field.mask) as target:
        labels = np.asarray(target)
        if (labels.ndim != 2 or labels.shape != image.shape or labels.dtype.kind not in "ui"
                or labels.min() < 0 or labels.max() > np.iinfo(np.int32).max):
            raise ValueError(f"Invalid full-field instance labels for {field.id}")
        return normalize_image(image), labels.astype(np.int32)


def _groups(row):
    diagnosis, prep, modality = (row[key] for key in ("Diagnosis", "Preparation", "Modality"))
    # Only these specimen classes are explicitly described as one patient's tissue each.
    # No field contains a donor, slide, or acquisition-session identifier in the CSV.
    specimen = None
    if prep == "tissue section" and diagnosis in {"Ganglioneuroblastoma", "Neuroblastoma", "Wilms"}:
        specimen = f"{diagnosis} cryosection (single source patient in publication)"
    return specimen, " | ".join([diagnosis, prep, modality])


def _archive(root: Path, download: bool) -> Path:
    directory = root / "archives"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "dataset.zip"
    if path.is_file() and _sha256(path) == ARCHIVE_SHA256:
        return path
    if not download:
        raise ValueError(f"Missing or incorrect {path}. Expected SHA-256 {ARCHIVE_SHA256}")
    with NamedTemporaryFile(dir=directory, suffix=".part", delete=False) as out:
        temporary = Path(out.name)
    try:
        with urlopen(ARCHIVE_URL, timeout=120) as response, temporary.open("wb") as out:
            shutil.copyfileobj(response, out)
        if _sha256(temporary) != ARCHIVE_SHA256:
            raise ValueError("Kromp dataset archive failed SHA-256 verification")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def prepare(root: str | Path, download: bool = True) -> Path:
    """Extract only original fluorescence TIFFs, full instance masks and source metadata.

    This step copies file bytes and verifies hashes. It does not score images or
    select any examples. Use the published split for any subsequent inspection.
    """
    root = Path(root)
    source = _archive(root, download)
    for name in ("rawimages", "groundtruth", "metadata"):
        (root / name).mkdir(exist_ok=True)
    manifest = StringIO(newline="")
    writer = None
    with ZipFile(source) as z:
        for filename in ("image_description.csv", "readme.txt", "cc0.html"):
            _atomic_write(root / "metadata" / filename, z.read(filename))
        table = z.read("image_description.csv").decode("utf-8-sig")
        records = list(csv.DictReader(StringIO(table), delimiter=";"))
        ids = {row["Image_Name"] for row in records}
        if len(records) != 79 or len(ids) != 79:
            raise ValueError("Unexpected field inventory in the Kromp release")
        for folder in ("rawimages", "groundtruth"):
            expected = {f"{folder}/{name}.tif" for name in ids}
            members = {name for name in z.namelist() if name.startswith(folder + "/") and name.endswith(".tif")}
            if expected != members:
                raise ValueError(f"Metadata and {folder} TIFFs disagree")
        for row in records:
            name = row["Image_Name"]
            group, source_group = _groups(row)
            record = dict(id=name, group=group, source_group=source_group,
                          split=row["Train-/Testset split"], pixel_size_um=None,
                          magnification=row["Magnification"], preparation=row["Preparation"],
                          diagnosis=row["Diagnosis"], modality=row["Modality"], device=row["Device"],
                          software=row["Software"], test_class=row["Testset class"] if row["Testset class"] != "-" else None)
            for column, folder in (("image", "rawimages"), ("mask", "groundtruth")):
                relative = f"{folder}/{name}.tif"
                data = z.read(relative)
                record[column] = relative
                record[column + "_sha256"] = hashlib.sha256(data).hexdigest()
                _atomic_write(root / relative, data)
            if writer is None:
                writer = csv.DictWriter(manifest, fieldnames=record.keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerow(record)
    contents = manifest.getvalue().encode("utf-8")
    provenance = {
        "accession": "S-BSST265", "curated_accession": "S-BIAD634",
        "source": "https://www.ebi.ac.uk/biostudies/studies/S-BSST265",
        "curated_source": "https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD634",
        "paper": PAPER, "archive_url": ARCHIVE_URL, "archive_sha256": ARCHIVE_SHA256,
        "manifest_sha256": hashlib.sha256(contents).hexdigest(),
        "license": "CC0 (original archive readme.txt and cc0.html)",
        "split": "Unmodified Train-/Testset split column of image_description.csv",
        "labels": "Original full-field groundtruth/ labeled TIFF. singlecell_groundtruth/ is a sampled annotator study.",
        "group": "Specimen inferred only for the three single-patient tissue section categories in the paper. "
                 "All other specimen and all acquisition-session identifiers are unavailable.",
        "source_group": "Diagnosis | Preparation | Modality from the source CSV. Shared acquisition conditions "
                        "form descriptive strata. A stratum can span donors, devices and magnifications.",
        "scale": "Native pixels. Archive CSV gives objective magnification but no calibrated specimen pixel size. "
                 "TIFF display DPI is not a specimen scale.",
        "population": "Expert-reviewed released labels describe eligible nuclei. The annotation workflow "
                      "discarded unusable objects. Fields from the same preparation may be correlated.",
    }
    _atomic_write(root / "provenance.json", (json.dumps(provenance, indent=2) + "\n").encode("utf-8"))
    _atomic_write(root / "manifest.csv", contents)
    return root / "manifest.csv"


def read_manifest(root: str | Path) -> list[KrompField]:
    root = Path(root)
    fields = []
    with (root / "manifest.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            row["image"] = root / row["image"]
            row["mask"] = root / row["mask"]
            row["group"] = row["group"] or None
            row["test_class"] = row["test_class"] or None
            row["pixel_size_um"] = float(row["pixel_size_um"]) if row["pixel_size_um"] else None
            fields.append(KrompField(**row))
    if len({f.id for f in fields}) != len(fields) or not fields:
        raise ValueError("The Kromp manifest must contain unique fields")
    if any(f.split not in {"train", "test"} for f in fields):
        raise ValueError("Unknown Kromp split")
    return fields


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/kromp"))
    parser.add_argument("--offline", action="store_true", help="Use an already downloaded and verified dataset.zip")
    args = parser.parse_args()
    print(prepare(args.out, download=not args.offline))
