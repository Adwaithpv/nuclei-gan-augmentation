"""Check native-field SEG/TRA coverage in both real Fluo-N2DL-HeLa training videos."""

import argparse
from io import BytesIO
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from PIL import Image

from .data import _sha256
from .fresh_data import _csv, _json


URL = "https://data.celltrackingchallenge.net/training-datasets/Fluo-N2DL-HeLa.zip"
SHA256 = "35dd99d58e071aba0b03880128d920bd1c063783cc280f9531fbdc5be614c82e"


def reference_coverage(segmentation, tracking):
    if segmentation.ndim != 2 or segmentation.shape != tracking.shape:
        raise ValueError("Tracking and segmentation rasters must share their native 2D grid")
    n_seg = len(np.unique(segmentation[segmentation > 0]))
    n_tra = len(np.unique(tracking[tracking > 0]))
    both = (segmentation > 0) & (tracking > 0)
    edges = np.unique(np.stack((segmentation[both], tracking[both]), axis=-1), axis=0)
    _, marker_count = np.unique(edges[:, 0], return_counts=True)
    _, segment_count = np.unique(edges[:, 1], return_counts=True)
    bijection = len(edges) == n_seg == n_tra and len(marker_count) == n_seg and len(segment_count) == n_tra
    return {
        "gold_seg_objects": n_seg, "gold_tracking_markers": n_tra,
        "tracking_markers_without_seg_overlap": n_tra-len(segment_count),
        "segments_without_tracking_overlap": n_seg-len(marker_count),
        "segments_overlapping_multiple_markers": int(np.count_nonzero(marker_count > 1)),
        "markers_overlapping_multiple_segments": int(np.count_nonzero(segment_count > 1)),
        "one_to_one_nonzero_overlap": bool(bijection),
    }


def audit(archive, output, download=True):
    archive, output = Path(archive), Path(output)
    if not archive.exists():
        if not download:
            raise ValueError(f"Missing {archive}. The official archive is at {URL}")
        archive.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=archive.parent, suffix=".part", delete=False) as tmp:
            candidate = Path(tmp.name)
        try:
            with urlopen(URL, timeout=120) as source, candidate.open("wb") as f:
                shutil.copyfileobj(source, f)
            if _sha256(candidate) != SHA256:
                raise ValueError("Downloaded HeLa archive hash mismatch")
            candidate.replace(archive)
        finally:
            candidate.unlink(missing_ok=True)
    if _sha256(archive) != SHA256:
        raise ValueError("HeLa archive hash mismatch")
    rows = []
    with ZipFile(archive) as z:
        for sequence in ("01", "02"):
            prefix = f"Fluo-N2DL-HeLa/{sequence}_GT/SEG/man_seg"
            for member in sorted(n for n in z.namelist() if n.startswith(prefix) and n.endswith(".tif")):
                frame = member[len(prefix):-4]
                tra_member = f"Fluo-N2DL-HeLa/{sequence}_GT/TRA/man_track{frame}.tif"
                with Image.open(BytesIO(z.read(member))) as seg, Image.open(BytesIO(z.read(tra_member))) as tra:
                    stats = reference_coverage(np.asarray(seg), np.asarray(tra))
                rows.append(dict(sequence=sequence, frame=frame, segmentation_member=member,
                                 tracking_member=tra_member, **stats))
    output.mkdir(parents=True, exist_ok=True)
    _csv(output / "frames.csv", rows)
    _json(output / "decision.json", {
        "dataset": "Fluo-N2DL-HeLa", "archive_url": URL, "archive_sha256": SHA256,
        "source": "https://celltrackingchallenge.net/2d-datasets/", "reference_description": "https://celltrackingchallenge.net/annotations/",
        "annotation_procedure": "https://public.celltrackingchallenge.net/documents/Annotation%20procedure.pdf",
        "criterion": "Use only publisher-marked, fully annotated gold segmentation frames from both training sequences. "
                     "Require verifiable complete reference identities over the native field for contacts, counts and isolated-object errors.",
        "gold_seg_frames": {s: sum(r["sequence"] == s for r in rows) for s in ("01", "02")},
        "one_to_one_seg_tracking_frames": sum(r["one_to_one_nonzero_overlap"] for r in rows),
        "frames_sha256": _sha256(output / "frames.csv"), "analysis": "reference-only; no model predictions",
        "eligibility": "No native full-field cohort verified. Omit supplementary scoring.",
        "basis": "The challenge protocol uses a 25-pixel lateral inset for this dataset. Even in the initial dense "
                 "annotation phase, annotators omit objects lying entirely outside the field of interest. Later gold "
                 "masks intentionally sample difficult phenotypes. The released ZIP distinguishes annotated time "
                 "points but supplies no per-frame flag establishing complete native-field object coverage. "
                 "For additional evidence, frames.csv enumerates SEG/TRA counts and all positive-pixel overlap "
                 "relations. A mismatch can reflect different manual identity judgments; even a bijection could "
                 "not establish completeness beyond the shared field of interest. The computational silver masks "
                 "and error-segmentation tracks do not satisfy the manual gold requirement.",
    })
    return output / "decision.json"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, default=Path("data/refinement/archives/Fluo-N2DL-HeLa.zip"))
    cli.add_argument("--out", type=Path, default=Path("results/contact_refinement/cohort/ctc_feasibility"))
    cli.add_argument("--offline", action="store_true", help="Use the original local challenge ZIP")
    args = cli.parse_args()
    print(audit(args.archive, args.out, not args.offline))
