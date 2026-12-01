"""Reproducible field selection, training runs and held-out evaluation."""

import csv
import hashlib
import json
import platform
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from .data import load_field, read_manifest, select_train_fields
from .metrics import field_metrics
from .training import TrainConfig, load_renderer, load_segmenter, predict_instances, render, train_arm
from .transforms import sample_crop


@dataclass(frozen=True)
class Run:
    phase: str
    budget: int
    repeat: int
    arm: str

    @property
    def path(self):
        return Path(self.phase) / f"n{self.budget}" / f"r{self.repeat}" / self.arm


def run_matrix(config, phase):
    if phase == "pilot":
        return [Run(phase, budget, 1, "A") for budget in config["pilot_budgets"]]
    if phase != "main":
        raise ValueError(f"Unknown phase {phase!r}")
    return [
        Run(phase, budget, repeat, arm)
        for budget in config["main_budgets"]
        for repeat in range(1, config["repeats"] + 1)
        for arm in ("ABCD" if budget in config["reconstruction_budgets"] else "ABC")
    ]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def lock_record(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Existing experiment differs at {path}. Use a new output directory.")
    else:
        write_json(path, value)


def digest(path):
    path = Path(path)
    if path.suffix == ".json":
        # Git can check out text with a different line ending on another platform.
        return hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_config(path):
    config = read_json(path)
    required = {"name", "base_seed", "pilot_budgets", "main_budgets", "repeats",
                "reconstruction_budgets", "training"}
    missing = required - config.keys()
    if missing:
        raise ValueError(f"Missing config settings: {sorted(missing)}")
    if type(config["base_seed"]) != int or config["base_seed"] < 0:
        raise ValueError("base_seed must be a nonnegative integer")
    if type(config["repeats"]) != int or config["repeats"] < 1:
        raise ValueError("repeats must be a positive integer")
    for key in ("pilot_budgets", "main_budgets", "reconstruction_budgets"):
        values = config[key]
        if not isinstance(values, list) or any(type(n) != int or n < 1 for n in values):
            raise ValueError(f"{key} must contain positive integer field counts")
        if len(values) != len(set(values)) or (key != "reconstruction_budgets" and not values):
            raise ValueError(f"Invalid budgets in {key}")
    if set(config["reconstruction_budgets"]) - set(config["main_budgets"]):
        raise ValueError("Reconstruction-only budgets must also belong to the main study")
    config["training"] = asdict(TrainConfig(**config["training"]))
    return config


def hardware(device):
    return {"device": device, "gpu": torch.cuda.get_device_name(device) if device.startswith("cuda") else None,
            "python": platform.python_version(),
            "packages": {"torch": str(torch.__version__), **{pkg: version(pkg) for pkg in
                         ("numpy", "scipy", "scikit-image", "pillow", "matplotlib", "tifffile")}}}


def published_fields(data_dir):
    data_dir = Path(data_dir)
    fields = read_manifest(data_dir)
    with Path(__file__).with_name("bbbc039_splits.csv").open(encoding="utf-8", newline="") as stream:
        official = {row["id"]: row["split"] for row in csv.DictReader(stream)}
    if {f.id: f.split for f in fields} != official or any(
        f.image != data_dir / "images" / f"{f.id}.tif" or
        f.mask != data_dir / "instances" / f"{f.id}.png" for f in fields
    ):
        raise ValueError("Field manifest differs from published BBBC039 identities, paths or partitions. "
                         "Run the prepare command to restore it.")
    return fields


def _density_indices(counts):
    # Preselect by count alone, independently of the model predictions.
    order = np.argsort(counts, kind="stable")
    return {int(order[0]), int(order[len(order) // 2]), int(order[-1])}


class Study:
    def __init__(self, data_dir, config_path, out, device):
        self.out = Path(out)
        self.config = checked_config(config_path)
        self.options = TrainConfig(**self.config["training"])
        self.device = device
        self.fields = published_fields(data_dir)
        self.val_fields = [f for f in self.fields if f.split == "validation"]
        self.cache = {}
        code_dir = Path(__file__).parent
        training_sources = {name: digest(code_dir / name) for name in
                            ("data.py", "models.py", "transforms.py", "training.py", "metrics.py")}
        lock_record(self.out / "study.json", {
            "schema_version": 1, "config": self.config,
            "split_digest": digest(Path(data_dir) / "manifest.csv"),
            "training_sources_sha256": training_sources,
        })

    def pairs(self, fields):
        for field in fields:
            if field.id not in self.cache:
                self.cache[field.id] = load_field(field)
        return [self.cache[field.id] for field in fields]

    def fit(self, run):
        seed = self.config["base_seed"] + run.repeat - 1
        fields = select_train_fields(self.fields, run.budget, seed)
        directory = self.out / run.path
        lock_record(directory / "selection.json", {**asdict(run), "seed": seed,
                    "train_ids": [f.id for f in fields], "validation_ids": [f.id for f in self.val_fields]})
        marker = directory / "training.json"
        checkpoints = [directory / "segmenter.pt"]
        if run.arm != "A":
            checkpoints.append(directory / "renderer.pt")
        if marker.exists() and all(p.is_file() for p in checkpoints):
            info = read_json(marker)
        else:
            if (self.out / "frozen.json").exists():
                raise ValueError("Missing trained run in a frozen study. Restore the original checkpoint.")
            print(f"Training {run.path}", flush=True)
            info = train_arm(self.pairs(fields), self.pairs(self.val_fields), run.arm, seed,
                             self.options, directory, device=self.device)
            info.update(hardware(self.device))
            if run.arm != "A":
                self.generation_examples(directory, fields, seed)
            write_json(marker, info)
        if run.phase == "pilot":
            self.score(run, self.val_fields, "validation", info)

    def generation_examples(self, directory, fields, seed):
        from .reporting import save_generation_example

        model = load_renderer(directory / "renderer.pt", device=self.device)
        rng = np.random.default_rng([seed, 9182])
        crops = [sample_crop(image, mask, self.options.crop_size, rng)
                 for image, mask in self.pairs(fields)]
        areas = [np.unique(mask[mask > 0], return_counts=True)[1] for _, mask in crops]
        chosen = _density_indices([len(a) for a in areas])
        eligible = [i for i, a in enumerate(areas) if a.size]
        if eligible:
            by_size = sorted(eligible, key=lambda i: np.median(areas[i]))
            chosen.update((by_size[0], by_size[-1]))
        for i in sorted(chosen):
            image, mask = crops[i]
            save_generation_example(directory, fields[i].id, image, mask,
                                    render(model, mask, device=self.device))

    def score(self, run, fields, split, info):
        from .reporting import save_field_example

        directory = self.out / run.path
        result = directory / "evaluation.json"
        checkpoint = directory / "segmenter.pt"
        checkpoint_hash = digest(checkpoint)
        if result.is_file() and read_json(result).get("checkpoint_sha256") == checkpoint_hash:
            return
        print(f"Scoring {run.path} on {len(fields)} real {split} fields", flush=True)
        pairs = self.pairs(fields)
        examples = _density_indices([np.count_nonzero(np.unique(m)) for _, m in pairs]) if split == "test" else set()
        model = load_segmenter(checkpoint, device=self.device)
        rows = []
        for i, (field, (image, mask)) in enumerate(zip(fields, pairs)):
            prediction = predict_instances(model, image, self.options, device=self.device)
            rows.append({"field_id": field.id, **field_metrics(mask, prediction)})
            if i in examples:
                save_field_example(directory, field.id, image, mask, prediction)
        write_json(result, {**asdict(run), "split": split, "fields": rows, **info,
                            "checkpoint_sha256": checkpoint_hash,
                            "evaluation_device": self.device, "evaluation_torch": str(torch.__version__),
                            "training_steps": info["segmenter_steps"], "generator_steps": info["renderer_steps"],
                            "note": self.config.get("note", "")})

    def evaluate(self):
        runs = run_matrix(self.config, "main")
        missing = [str(run.path) for run in runs if not (self.out / run.path / "training.json").exists()]
        if missing:
            raise ValueError(f"Train the full main matrix before test evaluation. Missing {', '.join(missing)}")
        hashes = {}
        for run in runs:
            names = ["segmenter.pt", "training.json", "selection.json"]
            if run.arm != "A":
                names.append("renderer.pt")
            for name in names:
                path = run.path / name
                hashes[path.as_posix()] = digest(self.out / path)
        lock_record(self.out / "frozen.json", {"study_sha256": digest(self.out / "study.json"),
                    "protocol_sha256": digest(__file__), "sha256": hashes})
        test = [field for field in self.fields if field.split == "test"]
        for run in runs:
            self.score(run, test, "test", read_json(self.out / run.path / "training.json"))
