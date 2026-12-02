"""Read the external Kromp et al. nuclear fluorescence collection (S-BSST265)."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
from io import BytesIO, StringIO
import json
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from skimage.measure import label

from .data import _atomic_write, _sha256, normalize_image


ARCHIVE_URL = "https://ftp.ebi.ac.uk/biostudies/fire/S-BSST/265/S-BSST265/Files/dataset.zip"
ARCHIVE_SHA256 = "8285987ed4d57c46a46a55a33c1c085875ea41f429b59cde31d249741aa07ad1"
PAPER = "https://doi.org/10.1038/s41597-020-00608-w"
AUTHOR_EXPORTER = ("https://github.com/perlfloccri/NuclearSegmentationPipeline/blob/"
                   "95de145140a8dbeab388c63eda172c18eff543ae/DataGenerator/Classes/Helper.py#L780-L810")
AUDIT_FILES = ("audit_fields.csv", "audit_objects.csv", "identity_audit.json")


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
    source_mask: Path | None = None
    source_mask_sha256: str = ""
    source_svg: Path | None = None
    source_svg_sha256: str = ""
    decoded_pixels_sha256: str = ""


def _pixels_hash(labels):
    return hashlib.sha256(np.ascontiguousarray(labels, dtype="<i4").tobytes()).hexdigest()


def _svg_owner(svg, shape):
    """Replicate the authors' ordered, rounded points rasterization with stable shape IDs."""
    root = ElementTree.fromstring(svg)
    layers = [e for e in root if e.get("id", "").lower() == "single_nuclei"]
    if len(layers) != 1 or root.get("transform") or layers[0].get("transform"):
        raise ValueError("Expected one untransformed Single_nuclei layer")
    height, width = shape
    canvas = Image.new("I", (width, height))
    painter = ImageDraw.Draw(canvas)
    elements = []
    for number, element in enumerate(layers[0], 1):
        kind = element.tag.rsplit("}", 1)[-1]
        if element.get("transform") or kind not in {"polygon", "polyline", "path"}:
            raise ValueError(f"Unexpected Single_nuclei element {number}")
        points = []
        for token in element.get("points", "").split():
            x, y = token.split(",")
            points.append((round(float(x)), round(float(y))))
        area = 0
        if points:
            x, y = zip(*points)
            left, top = max(min(x), 0), max(min(y), 0)
            right, bottom = min(max(x) + 1, width), min(max(y) + 1, height)
            if right > left and bottom > top:
                stamp = Image.new("1", (right - left, bottom - top))
                ImageDraw.Draw(stamp).polygon([(x-left, y-top) for x, y in points], fill=1)
                area = int(np.count_nonzero(np.asarray(stamp)))
            painter.polygon(points, fill=number)
        elements.append(dict(source_element=number, element_type=kind,
                             points_present=int(bool(points)), painted_pixels=area))
    return np.asarray(canvas), elements


def _components_by_id(labels):
    # Equal-valued regions may remain disconnected after another polygon overpaints them.
    regions = label(labels, background=0, connectivity=2)
    ids, first = np.unique(regions, return_index=True)
    return Counter(int(v) for v in labels.ravel()[first[ids != 0]])


def decode_instances(native, svg):
    """Restore source object identity on the published TIFF foreground without altering its support."""
    if native.ndim != 2 or native.dtype.kind not in "ui" or native.min() < 0:
        raise ValueError("Expected a nonnegative integer instance TIFF")
    owners, elements = _svg_owner(svg, native.shape)
    step = int(native.max()) + 1
    codes, counts = np.unique(owners.astype(np.int64) * step + native, return_counts=True)
    intersections = defaultdict(dict)
    for code, count in zip(codes.tolist(), counts.tolist()):
        owner, raster = divmod(code, step)
        intersections[owner][raster] = count
    source_ids = defaultdict(list)
    for row in elements:
        owner = row["source_element"]
        overlaps = intersections[owner]
        claimed = {k: v for k, v in overlaps.items() if k}
        visible, shared = sum(overlaps.values()), sum(claimed.values())
        row.update(visible_pixels=visible, native_positive_pixels=shared, svg_only_pixels=visible-shared,
                   native_intersections=json.dumps(claimed, separators=(",", ":")), native_id=None,
                   dominant_pixels=0, dominant_fraction_of_visible=None, dominant_fraction_of_native_overlap=None,
                   decoded_id=None, decoded_pixels=0, inferred_pixels=0, decoded_components_8=0)
        if claimed:
            largest = max(claimed.values())
            best = [v for v in claimed if claimed[v] == largest]
            if len(best) != 1 or largest * 2 <= shared:
                raise ValueError(f"Missing unique majority native ID for source element {owner}")
            raster = best[0]
            row.update(status="matched", native_id=raster, dominant_pixels=largest,
                       dominant_fraction_of_visible=largest/visible, dominant_fraction_of_native_overlap=largest/shared)
            source_ids[raster].append(owner)
        elif not row["points_present"]:
            row["status"] = "without_exportable_points"
        elif not row["painted_pixels"]:
            row["status"] = "outside_raster"
        elif not visible:
            row["status"] = "fully_overpainted"
        else:
            row["status"] = "outside_native_foreground"
    native_counts = dict(zip(*[a.tolist() for a in np.unique(native, return_counts=True)]))
    native_counts.pop(0, None)
    if set(source_ids) != set(native_counts):
        raise ValueError("A positive TIFF ID has no matched source element")
    decoded = native.astype(np.int32)
    next_id = step
    bounds = ndi.find_objects(native)
    for raster in sorted(source_ids):
        members = source_ids[raster]
        if len(members) == 1:
            row = elements[members[0]-1]
            row.update(decoded_id=raster, decoded_pixels=native_counts[raster])
            continue
        box = bounds[raster-1]
        inside, visible = native[box] == raster, owners[box]
        unresolved = inside & ~np.isin(visible, members)
        nearest = np.zeros(inside.shape, dtype=np.int32)
        minimum = np.full(int(unresolved.sum()), np.inf)
        for owner in members:  # Document order breaks exact Euclidean distance ties.
            seeds = inside & (visible == owner)
            nearest[seeds] = owner
            if minimum.size:
                distance = ndi.distance_transform_edt(~seeds)[unresolved]
                better = distance < minimum
                assigned = nearest[unresolved]
                assigned[better] = owner
                nearest[unresolved] = assigned
                minimum[better] = distance[better]
        for position, owner in enumerate(members):
            number = raster if position == 0 else next_id
            next_id += int(position > 0)
            pixels = nearest == owner
            decoded[box][pixels] = number
            elements[owner-1].update(decoded_id=number, decoded_pixels=int(pixels.sum()),
                                     inferred_pixels=int((pixels & unresolved).sum()))
    if not np.array_equal(native > 0, decoded > 0):
        raise AssertionError("Decoded foreground differs from the released raster")
    original_components = _components_by_id(native)
    components = _components_by_id(decoded) if next_id > step else original_components
    for row in elements:
        if row["decoded_id"] is not None:
            row["decoded_components_8"] = components[row["decoded_id"]]
    statuses = Counter(row["status"] for row in elements)
    info = dict(native_ids=len(native_counts), decoded_ids=len(components),
                native_components_8=sum(original_components.values()), decoded_components_8=sum(components.values()),
                native_multipart_ids=sum(n > 1 for n in original_components.values()),
                decoded_multipart_ids=sum(n > 1 for n in components.values()),
                split_native_ids=sum(len(ids) > 1 for ids in source_ids.values()), svg_elements=len(elements),
                matched_elements=statuses["matched"], without_exportable_points=statuses["without_exportable_points"],
                outside_raster=statuses["outside_raster"], fully_overpainted=statuses["fully_overpainted"],
                outside_native_foreground=statuses["outside_native_foreground"], foreground_pixels=sum(native_counts.values()),
                native_only_pixels=int(((owners == 0) & (native > 0)).sum()),
                svg_only_pixels=int(((owners > 0) & (native == 0)).sum()),
                cross_id_pixels=sum(r["native_positive_pixels"]-r["dominant_pixels"] for r in elements),
                inferred_pixels_in_split_ids=sum(r["inferred_pixels"] for r in elements),
                foreground_delta_pixels=int(np.count_nonzero((decoded > 0) != (native > 0))),
                native_pixels_sha256=_pixels_hash(native), decoded_pixels_sha256=_pixels_hash(decoded))
    return decoded, info, elements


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
        if field.decoded_pixels_sha256 and _pixels_hash(labels) != field.decoded_pixels_sha256:
            raise ValueError(f"Decoded object identities differ from manifest for {field.id}")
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


def _preserve_member(path, contents):
    digest = hashlib.sha256(contents).hexdigest()
    if path.exists():
        if _sha256(path) != digest:
            raise ValueError(f"Existing extracted source differs from the verified archive: {path}")
    else:
        _atomic_write(path, contents)
    return digest


def _csv_bytes(rows):
    text = StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue().encode("utf-8")


def _json_bytes(item):
    return (json.dumps(item, indent=2) + "\n").encode("utf-8")


def prepare(root: str | Path, download: bool = True, audit_out: str | Path | None = None) -> Path:
    """Preserve source bytes and audit every field's object ownership against its source SVG."""
    root = Path(root)
    source = _archive(root, download)
    for name in ("rawimages", "groundtruth", "groundtruth_svgs", "instances", "metadata"):
        (root / name).mkdir(exist_ok=True)
    manifest, audit_fields, audit_objects = [], [], []
    with ZipFile(source) as z:
        for filename in ("image_description.csv", "readme.txt", "cc0.html"):
            _preserve_member(root / "metadata" / filename, z.read(filename))
        table = z.read("image_description.csv").decode("utf-8-sig")
        records = list(csv.DictReader(StringIO(table), delimiter=";"))
        ids = {row["Image_Name"] for row in records}
        if len(records) != 79 or len(ids) != 79:
            raise ValueError("Unexpected field inventory in the Kromp release")
        for folder, suffix in (("rawimages", ".tif"), ("groundtruth", ".tif"), ("groundtruth_svgs", ".svg")):
            expected = {f"{folder}/{name}{suffix}" for name in ids}
            members = {name for name in z.namelist() if name.startswith(folder + "/") and name.endswith(suffix)}
            if expected != members:
                raise ValueError(f"Metadata and {folder} inventory disagree")
        for row in records:
            name = row["Image_Name"]
            group, source_group = _groups(row)
            record = dict(id=name, group=group, source_group=source_group,
                          split=row["Train-/Testset split"], pixel_size_um=None,
                          magnification=row["Magnification"], preparation=row["Preparation"],
                          diagnosis=row["Diagnosis"], modality=row["Modality"], device=row["Device"],
                          software=row["Software"], test_class=row["Testset class"] if row["Testset class"] != "-" else None)
            for column, folder, suffix in (("image", "rawimages", ".tif"), ("source_mask", "groundtruth", ".tif"),
                                           ("source_svg", "groundtruth_svgs", ".svg")):
                relative = f"{folder}/{name}{suffix}"
                record[column] = relative
                record[column + "_sha256"] = _preserve_member(root / relative, z.read(relative))
            with Image.open(root / record["source_mask"]) as raster:
                native = np.asarray(raster)
            decoded, info, elements = decode_instances(native, (root / record["source_svg"]).read_bytes())
            record.update(mask=record["source_mask"], mask_sha256=record["source_mask_sha256"],
                          decoded_pixels_sha256=info["decoded_pixels_sha256"])
            if info["split_native_ids"]:
                buffer = BytesIO()
                Image.fromarray(decoded).save(buffer, format="TIFF")
                record["mask"] = f"instances/{name}.tif"
                payload = buffer.getvalue()
                _atomic_write(root / record["mask"], payload)
                record["mask_sha256"] = hashlib.sha256(payload).hexdigest()
            manifest.append(record)
            audit_fields.append(dict(field_id=name, split=record["split"], **info))
            audit_objects.extend(dict(field_id=name, **obj) for obj in elements)
    contents = _csv_bytes(manifest)
    _atomic_write(root / "audit_fields.csv", _csv_bytes(audit_fields))
    _atomic_write(root / "audit_objects.csv", _csv_bytes(audit_objects))
    identity = {
        "source_archive_sha256": ARCHIVE_SHA256, "author_exporter": AUTHOR_EXPORTER,
        "manifest_sha256": hashlib.sha256(contents).hexdigest(),
        "audit_fields_sha256": _sha256(root / "audit_fields.csv"), "audit_objects_sha256": _sha256(root / "audit_objects.csv"),
        "fields": len(manifest), "changed_fields": [f["field_id"] for f in audit_fields if f["split_native_ids"]],
        "totals": {k: sum(f[k] for f in audit_fields) for k in audit_fields[0]
                   if isinstance(audit_fields[0][k], int)},
        "rasterization": "One-based DOM order on the case-insensitive Single_nuclei layer, native image coordinates, "
                         "nearest-even integer rounding, Pillow polygon fill; later elements overpaint earlier ones. "
                         "The source exporter draws elements with points, including closed polylines; paths without "
                         "points remain inventoried. Other layers are outside the nuclear instance reference.",
        "correspondence": "Each visible source polygon that intersects TIFF foreground has a unique majority TIFF ID "
                          "over its positive-pixel intersections. All native IDs must be claimed. Each distinct "
                          "source element mapped to a native ID is a separate instance. SVG-only or unexported shapes "
                          "contribute no new foreground or objects. A source object can retain disconnected remnants.",
        "ownership": "Within a multiply claimed scalar ID, intersections of its own source elements with its original "
                     "positive support determine pixel identity. Remaining pixels of that scalar use the closest "
                     "such source seed in Euclidean pixel-center distance, ties to the earlier source element. No "
                     "source-only foreground is added. Other native IDs retain every pixel.",
        "numbering": "Unchanged and first matched source element per scalar retain their native ID. Additional "
                     "source elements use consecutive IDs above the maximum native ID, in native-ID then source order.",
        "pixel_hash": "SHA-256 of C-order little-endian int32 pixel values. File SHA-256s and original archive paths "
                      "are in manifest.csv. Source and decoded support use native image dimensions.",
        "audit_objects": "painted_pixels precedes overpainting. visible_pixels follows overpainting. "
                         "native_intersections counts positive TIFF IDs on visible support. dominant_pixels is "
                         "the intersection with the matched native ID. inferred_pixels counts nearest-seed ownership "
                         "in split IDs. decoded_components_8 counts disconnected retained parts of one final nucleus.",
        "limits": "Full biological object coverage, skipped path-only objects, ties in ambiguous leftover spatial "
                  "ownership and possible annotation revisions cannot be adjudicated from released files alone. "
                  "The corrected target is instance identity on the released TIFF foreground.",
    }
    _atomic_write(root / "identity_audit.json", _json_bytes(identity))
    provenance = {
        "accession": "S-BSST265", "curated_accession": "S-BIAD634",
        "source": "https://www.ebi.ac.uk/biostudies/studies/S-BSST265",
        "curated_source": "https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD634",
        "paper": PAPER, "archive_url": ARCHIVE_URL, "archive_sha256": ARCHIVE_SHA256,
        "manifest_sha256": hashlib.sha256(contents).hexdigest(),
        "license": "CC0 (original archive readme.txt and cc0.html)",
        "split": "Unmodified Train-/Testset split column of image_description.csv",
        "labels": "Source-supported instances on native TIFF foreground. Original groundtruth/ and groundtruth_svgs/ "
                  "remain byte-exact archive members. Changed instance rasters are in instances/.",
        "identity_audit_sha256": _sha256(root / "identity_audit.json"),
        "group": "Specimen inferred only for the three single-patient tissue section categories in the paper. "
                 "All other specimen and all acquisition-session identifiers are unavailable.",
        "source_group": "Diagnosis | Preparation | Modality from the source CSV. Shared acquisition conditions "
                        "form descriptive strata. A stratum can span donors, devices and magnifications.",
        "scale": "Native pixels. Archive CSV gives objective magnification but no calibrated specimen pixel size. "
                 "TIFF display DPI is not a specimen scale.",
        "population": "Expert-reviewed released labels describe eligible nuclei. The annotation workflow "
                      "discarded unusable objects. Fields from the same preparation may be correlated.",
    }
    _atomic_write(root / "provenance.json", _json_bytes(provenance))
    _atomic_write(root / "manifest.csv", contents)
    if audit_out is not None:
        audit_out = Path(audit_out)
        audit_out.mkdir(parents=True, exist_ok=True)
        for filename in (*AUDIT_FILES, "manifest.csv", "provenance.json"):
            _atomic_write(audit_out / filename, (root / filename).read_bytes())
    return root / "manifest.csv"


def read_manifest(root: str | Path) -> list[KrompField]:
    root = Path(root)
    fields = []
    with (root / "manifest.csv").open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if "decoded_pixels_sha256" not in (reader.fieldnames or []):
            raise ValueError(f"Legacy scalar-only Kromp manifest. Prepare the verified archive with "
                             f"python -m nuclei.kromp_data --offline --out \"{root}\"")
        for row in reader:
            for path in ("image", "mask", "source_mask", "source_svg"):
                row[path] = root / row[path]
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
    parser.add_argument("--audit-out", type=Path, help="Copy source audit, manifest and provenance into the study cohort")
    args = parser.parse_args()
    print(prepare(args.out, download=not args.offline, audit_out=args.audit_out))
