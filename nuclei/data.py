"""Prepare the original BBBC039v1 fields using the Broad-published partitions.

Data: https://bbbc.broadinstitute.org/BBBC039
Reference decoder: https://gist.github.com/jccaicedo/15e811722fca51e3ae90e8b43057f075
"""

import csv
from dataclasses import dataclass
import hashlib
from io import BytesIO
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw
from skimage.measure import label
from skimage.segmentation import find_boundaries


URL = "https://data.broadinstitute.org/bbbc/BBBC039"
ARCHIVES = {
    "metadata.zip": "a2c1f900bed9ba92a99553efd4c2ae98598433691c7401d818653ab61110deb2",
    "images.zip": "6f30a5d4fe38c928ded972704f085975f8dc0d65d9aa366df00e5a9d449fddd7",
    "masks.zip": "f9e6043d8ca56344a4886f96a700d804d6ee982f31e2b2cd3194af2a053c2710",
}
SPLIT_FILES = {"train": "training.txt", "validation": "validation.txt", "test": "test.txt"}


@dataclass(frozen=True)
class Field:
    id: str
    split: str
    image: Path
    mask: Path


def decode_annotation(encoded: np.ndarray) -> np.ndarray:
    """Label connected pixels of *equal color*, including diagonal connections."""
    if encoded.ndim == 3:
        encoded = encoded[:, :, 0]
    if encoded.ndim != 2 or encoded.dtype.kind not in "ui":
        raise ValueError("Expected a two-dimensional integer color channel")
    return label(encoded, connectivity=2, background=0).astype(np.int32)


def normalize_image(image: np.ndarray) -> np.ndarray:
    """Scale a complete field to [0,1] using its 1st and 99.8th percentiles."""
    if image.ndim != 2 or not image.size or image.dtype.kind not in "uif":
        raise ValueError("Expected a nonempty two-dimensional numeric microscopy field")
    if image.dtype.kind == "f" and not np.isfinite(image).all():
        raise ValueError("Microscopy field contains non-finite pixels")
    low, high = np.percentile(image, (1, 99.8)).astype(np.float32)
    if high <= low:
        low, high = np.float32(image.min()), np.float32(image.max())
    if high <= low:
        return np.zeros(image.shape, dtype=np.float32)
    return np.clip((image.astype(np.float32) - low) / (high - low), 0, 1)


def load_field(field: Field) -> tuple[np.ndarray, np.ndarray]:
    """Return a normalized original image and the decoded integer instance map."""
    with Image.open(field.image) as source, Image.open(field.mask) as target:
        image = normalize_image(np.asarray(source))
        mask = np.array(target, dtype=np.int32)
    if image.shape != mask.shape or mask.min() < 0:
        raise ValueError(f"Invalid paired image and instance mask for {field.id}")
    return image, mask


def read_manifest(root: Path | str) -> list[Field]:
    root = Path(root)
    with (root / "manifest.csv").open(encoding="utf-8", newline="") as stream:
        fields = [
            Field(row["id"], row["split"], root / row["image"], root / row["mask"])
            for row in csv.DictReader(stream)
        ]
    if not fields or len({f.id for f in fields}) != len(fields):
        raise ValueError("The manifest must contain unique fields")
    if any(f.split not in SPLIT_FILES for f in fields):
        raise ValueError("Unknown field partition in manifest")
    return fields


def select_train_fields(fields: list[Field], budget: int, seed: int) -> list[Field]:
    """Use prefixes of a stable permutation so larger budgets contain smaller ones."""
    candidates = sorted((f for f in fields if f.split == "train"), key=lambda f: f.id)
    if not 1 <= budget <= len(candidates):
        raise ValueError(f"Training budget {budget} outside available range 1..{len(candidates)}")
    indices = np.random.default_rng(seed).permutation(len(candidates))[:budget]
    return [candidates[i] for i in indices]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _ensure_archive(directory: Path, name: str, expected: str, download: bool) -> Path:
    path = directory / name
    if path.is_file() and _sha256(path) == expected:
        return path
    if not download:
        raise ValueError(f"Missing or incorrect {path}. Expected SHA-256 {expected}")
    # Close temporary files before reopening or replacing them on Windows.
    with NamedTemporaryFile(dir=directory, delete=False, suffix=".part") as out:
        temp = Path(out.name)
    try:
        with urlopen(f"{URL}/{name}", timeout=120) as response, temp.open("wb") as out:
            shutil.copyfileobj(response, out)
        if _sha256(temp) != expected:
            raise ValueError(f"Download failed integrity check for {name}")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return path


def _published_splits(archive: ZipFile) -> list[tuple[str, str]]:
    published = []
    for split, filename in SPLIT_FILES.items():
        names = archive.read("metadata/" + filename).decode("utf-8").splitlines()
        published.extend((Path(name).stem, split) for name in names)
    snapshot = Path(__file__).with_name("bbbc039_splits.csv")
    with snapshot.open(encoding="utf-8", newline="") as stream:
        fixed = [(row["id"], row["split"]) for row in csv.DictReader(stream)]
    if published != fixed or len({field for field, _ in published}) != len(published):
        raise ValueError("Published metadata does not match the fixed BBBC039v1 partitions")
    return published


def _atomic_write(path: Path, data: bytes) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False, suffix=".part") as out:
        temp = Path(out.name)
    try:
        temp.write_bytes(data)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _write_preview(root: Path, fields: list[Field]) -> None:
    # Development previews use only training fields.
    examples = [field for field in fields if field.split == "train"][:3]
    panel = Image.new("RGB", (696 * 2, (520 + 22) * len(examples)), "white")
    draw = ImageDraw.Draw(panel)
    for index, field in enumerate(examples):
        image, mask = load_field(field)
        gray = np.repeat((image[:, :, None] * 255).astype(np.uint8), 3, axis=2)
        overlay = gray.copy()
        overlay[find_boundaries(mask, mode="inner")] = (255, 152, 40)
        top = index * 542
        draw.text((6, top + 4), f"{field.id}   |   real fluorescence", fill="black")
        draw.text((702, top + 4), f"Annotation contours   |   {mask.max()} nuclei", fill="black")
        panel.paste(Image.fromarray(gray), (0, top + 22))
        panel.paste(Image.fromarray(overlay), (696, top + 22))
    with BytesIO() as out:
        panel.save(out, format="PNG")
        _atomic_write(root / "training_overlays.png", out.getvalue())


def prepare(root: Path | str, download: bool = True) -> Path:
    """Verify the archives, decode every field, then publish the split manifest.

    Place the three original zip files under root/archives to run offline.
    The TIFFs keep their original bit depth. The PNGs under instances/ store
    decoded integer labels, including independent IDs for touching nuclei.
    """
    root = Path(root)
    for folder in ("archives", "images", "instances"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    archives = {
        name: _ensure_archive(root / "archives", name, checksum, download)
        for name, checksum in ARCHIVES.items()
    }
    with ZipFile(archives["metadata.zip"]) as metadata:
        partitions = _published_splits(metadata)
    with ZipFile(archives["images.zip"]) as images, ZipFile(archives["masks.zip"]) as masks:
        for field_id, _ in partitions:
            image_path = f"images/{field_id}.tif"
            image_bytes = images.read(image_path)
            with Image.open(BytesIO(image_bytes)) as original:
                image = np.asarray(original)
                if image.dtype != np.uint16 or image.shape != (520, 696):
                    raise ValueError(f"Expected a 520 by 696 uint16 TIFF for {field_id}")
            with Image.open(BytesIO(masks.read(f"masks/{field_id}.png"))) as raw:
                instances = decode_annotation(np.asarray(raw))
            if instances.shape != image.shape or instances.max() > np.iinfo(np.uint16).max:
                raise ValueError(f"Invalid annotation for {field_id}")
            _atomic_write(root / image_path, image_bytes)
            with BytesIO() as out:
                Image.fromarray(instances.astype(np.uint16)).save(out, format="PNG")
                _atomic_write(root / "instances" / f"{field_id}.png", out.getvalue())
    # Field IDs and paths in the frozen metadata are plain ASCII with no CSV metacharacters.
    manifest = "id,split,image,mask\n" + "".join(
        f"{name},{split},images/{name}.tif,instances/{name}.png\n" for name, split in partitions
    )
    _atomic_write(root / "manifest.csv", manifest.encode("ascii"))
    _write_preview(root, read_manifest(root))
    return root / "manifest.csv"
