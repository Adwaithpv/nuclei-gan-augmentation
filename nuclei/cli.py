"""Command line entry points for data preparation, experiments and inference."""

import argparse
import csv
from pathlib import Path
import sysconfig

from filelock import FileLock, Timeout
import numpy as np
from PIL import Image
import tifffile
import torch
from skimage.measure import regionprops

from .data import normalize_image, prepare
from .study import Study, digest, read_json, run_matrix
from .training import TrainConfig, load_renderer, load_segmenter, predict_instances, render


def resolve_device(value):
    if value == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if value == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch installation")
    return value


def read_plane(source):
    if source.suffix.lower() in (".tif", ".tiff"):
        return tifffile.imread(source)
    with Image.open(source) as image:
        return np.array(image)


def render_mask(checkpoint, source, output, device):
    mask = read_plane(source)
    if mask.ndim != 2 or min(mask.shape) < 8 or mask.dtype.kind not in "ui" or mask.min() < 0:
        raise ValueError("Rendering requires a 2D nonnegative integer instance map at least 8 by 8 pixels")
    if source.resolve() == output.resolve() or output.suffix.lower() not in (".tif", ".tiff"):
        raise ValueError("Use a separate .tif or .tiff output path for the synthetic image")
    model = load_renderer(checkpoint, device)
    generated = render(model, mask, device)
    output.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(output, np.rint(65535 * generated.clip(0, 1)).astype(np.uint16), photometric="minisblack")
    print(f"Wrote normalized synthetic fluorescence to {output}")


def predict(checkpoint, source, output, device, refinement=None):
    if source.resolve() == (output / "instances.tif").resolve():
        raise ValueError("Choose an output directory that keeps the source image separate from instances.tif")
    model = load_segmenter(checkpoint, device)
    config = TrainConfig(**torch.load(checkpoint, map_location="cpu", weights_only=True)["config"])
    raw = read_plane(source)
    if raw.ndim != 2 or any(side < 8 for side in raw.shape) or not np.isfinite(raw).all():
        raise ValueError("Inference requires one finite grayscale field with both dimensions at least eight")
    image = normalize_image(raw)
    if refinement is None:
        labels = predict_instances(model, image, config, device)
    else:
        from .contact_refinement import probability_maps, refine_instances
        calibration = read_json(refinement)
        if digest(checkpoint) not in calibration["checkpoint_sha256"].values():
            raise ValueError("This checkpoint was not used to calibrate the selected decoder.")
        foreground, boundary = probability_maps(model, image, device)
        labels = refine_instances(image, foreground, boundary, config, calibration["parameters"])
    output.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(output / "instances.tif", labels.astype(np.uint32), photometric="minisblack")
    with (output / "measurements.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["instance_id", "area_px", "centroid_row_px", "centroid_col_px",
                         "eccentricity", "perimeter_px"])
        for nucleus in regionprops(labels):
            writer.writerow([nucleus.label, int(nucleus.area), *nucleus.centroid,
                             nucleus.eccentricity, nucleus.perimeter])
    print(f"Identified {np.count_nonzero(np.unique(labels))} nuclei. Wrote measurements and instance labels to {output}")


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="command", required=True)
    default_config = Path(__file__).resolve().parents[1] / "configs" / "study.json"
    if not default_config.is_file():
        default_config = Path(sysconfig.get_path("data")) / "share" / "nuclei-gan-study" / "study.json"
    data = actions.add_parser("prepare", help="Fetch and decode the published BBBC039 data")
    data.add_argument("--data", type=Path, default=Path("data/bbbc039"))
    data.add_argument("--offline", action="store_true", help="Use existing original archives")
    for command, description in (
        ("pilot", "Fit conventional baselines and score only on validation fields"),
        ("train", "Fit main-study arms with validation selection"),
        ("evaluate", "Freeze the entire main matrix and evaluate real test fields"),
        ("run", "Run the pilot, main study, held-out evaluation, and reporting"),
    ):
        sub = actions.add_parser(command, help=description)
        sub.add_argument("--config", type=Path, default=default_config)
        sub.add_argument("--data", type=Path, default=Path("data/bbbc039"))
        sub.add_argument("--out", type=Path, default=Path("results/bbbc039"))
        sub.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
        if command in ("train", "pilot"):
            sub.add_argument("--budget", type=int)
        if command == "train":
            sub.add_argument("--repeat", type=int)
            sub.add_argument("--arm", choices=list("ABCD"))
    report = actions.add_parser("report", help="Build tables, figures and report from recorded field scores")
    report.add_argument("--out", type=Path, default=Path("results/bbbc039"))
    report.add_argument("--bootstrap", type=int, default=1000)
    inference = actions.add_parser("predict", help="Segment and measure a new grayscale field")
    inference.add_argument("checkpoint", type=Path)
    inference.add_argument("image", type=Path)
    inference.add_argument("--out", type=Path, required=True)
    inference.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    inference.add_argument("--refinement", type=Path, help="Apply a calibrated contact decoder from its calibration JSON")
    synthesis = actions.add_parser("render", help="Generate fluorescence for a decoded instance mask")
    synthesis.add_argument("checkpoint", type=Path)
    synthesis.add_argument("mask", type=Path)
    synthesis.add_argument("--out", type=Path, required=True)
    synthesis.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return cli


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    try:
        if args.command == "prepare":
            print(prepare(args.data, download=not args.offline))
            return
        torch.set_num_threads(min(4, torch.get_num_threads()))
        if args.command == "predict":
            predict(args.checkpoint, args.image, args.out, resolve_device(args.device), args.refinement)
            return
        if args.command == "render":
            render_mask(args.checkpoint, args.mask, args.out, resolve_device(args.device))
            return
        args.out.mkdir(parents=True, exist_ok=True)
        with FileLock(str(args.out / ".study.lock"), timeout=0):
            if args.command != "report":
                study = Study(args.data, args.config, args.out, resolve_device(args.device))
                for stage, phase in (("pilot", "pilot"), ("train", "main")):
                    if args.command in (stage, "run"):
                        runs = run_matrix(study.config, phase)
                        selected = [r for r in runs if all(getattr(args, k, None) in (None, getattr(r, k))
                                    for k in ("budget", "repeat", "arm"))]
                        if not selected:
                            raise ValueError("This selection has no runs in the configured study")
                        for run in selected:
                            study.fit(run)
                if args.command in ("evaluate", "run"):
                    study.evaluate()
            if args.command in ("run", "report"):
                from .reporting import build_report
                print(build_report(args.out, bootstrap=getattr(args, "bootstrap", 1000)))
    except Timeout:
        cli.exit(2, "A process is already writing to this study directory.\n")
    except (ValueError, FileNotFoundError) as error:
        cli.exit(2, f"{error}\n")
