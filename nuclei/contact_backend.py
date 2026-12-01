"""Cross each original 10-field boundary-GAN fit with the opposite training backend.

Run in a CUDA-enabled environment. Pass --cpu-python to use the original CPU-only
PyTorch build for the CPU fits. All six renderers are scored with the parent
interpreter on CPU. Only measurements and provenance persist after the run.
"""

import argparse
import csv
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from .contact_audit import write_csv
from .contacts import merge_pair, pick_contact, summarize_contact
from .data import load_field, select_train_fields
from .study import digest, hardware, published_fields, read_json, write_json
from .training import TrainConfig, _save_model, _synchronize, _train_renderer, load_renderer
from .transforms import condition


def _csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _spec(data, study, repeat):
    record = read_json(study / "study.json")
    lock = read_json(study / "frozen.json")
    if digest(study / "study.json") != lock["study_sha256"]:
        raise ValueError("Frozen study configuration checksum mismatch")
    if digest(data / "manifest.csv") != record["split_digest"]:
        raise ValueError("Published field manifest checksum mismatch")
    for name, expected in record["training_sources_sha256"].items():
        if digest(Path(__file__).with_name(name)) != expected:
            raise ValueError(f"Original model or data implementation changed at {name}")
    run = Path(f"main/n10/r{repeat}/C")
    for name in ("renderer.pt", "selection.json", "training.json"):
        if digest(study / run / name) != lock["sha256"][(run / name).as_posix()]:
            raise ValueError(f"Frozen source changed at {run / name}")
    spec = read_json(study / run / "selection.json")
    seed = record["config"]["base_seed"] + repeat - 1
    fields = select_train_fields(published_fields(data), 10, seed)
    if (spec["arm"], spec["budget"], spec["repeat"], spec["seed"]) != ("C", 10, repeat, seed):
        raise ValueError(f"Selection seed or condition mismatch for repeat {repeat}")
    if spec["train_ids"] != [f.id for f in fields] or any(f.split != "train" for f in fields):
        raise ValueError(f"Training ID order mismatch for repeat {repeat}")
    cfg = record["config"]["training"]
    checkpoint = torch.load(study / run / "renderer.pt", map_location="cpu", weights_only=True)
    if (checkpoint["seed"], checkpoint["arm"], checkpoint["config"]) != (seed, "C", cfg):
        raise ValueError(f"Source checkpoint seed, arm or settings mismatch for repeat {repeat}")
    original = read_json(study / run / "training.json")
    device = "cuda" if original["device"] == "cpu" else "cpu"
    return run, fields, seed, TrainConfig(**cfg), original, device


def _refit(data, study, repeat, scratch):
    run, fields, seed, cfg, original, device = _spec(data, study, repeat)
    pairs = [load_field(field) for field in fields]
    torch.set_num_threads(min(4, torch.get_num_threads()))
    _synchronize(device)
    start = perf_counter()
    trained = _train_renderer(pairs, "C", seed, cfg, device)
    _synchronize(device)
    seconds = perf_counter() - start
    weights = scratch / f"r{repeat}.pt"
    _save_model(weights, trained, cfg, conditioning="boundary", arm="C", seed=seed)
    record = {
        "repeat": repeat, "seed": seed, "train_ids": [f.id for f in fields],
        "selection_sha256": digest(study / run / "selection.json"),
        "source_model_sha256": digest(study / run / "renderer.pt"),
        "source_backend": original["device"], "source_gpu": original["gpu"],
        "source_packages": original["packages"], "source_python": original["python"],
        "source_renderer_seconds": original["renderer_seconds"],
        "refit_model_sha256": digest(weights), "refit_renderer_seconds": seconds,
        "refit_hardware": hardware(device), "threads": torch.get_num_threads(),
        "cuda_runtime": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "tf32_convolution": torch.backends.cudnn.allow_tf32, "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
    }
    write_json(scratch / f"r{repeat}.json", record)
    print(f"Refit repeat {repeat} on {device} in {seconds:.1f} seconds", flush=True)


def _validation_contacts(data, audit):
    meta = read_json(audit / "audit.json")
    if meta["split"] != "validation" or meta["inference_device"] != "cpu":
        raise ValueError("Expected a validation-only CPU contact audit")
    fields = {f.id: f for f in published_fields(data) if f.split == "validation"}
    entries = _csv(audit / "fields.csv")
    if len(entries) != len(fields) or set(fields) != {r["field_id"] for r in entries}:
        raise ValueError("The audit must cover the original validation fields")
    contacts = {}
    for row in entries:
        if int(row["eligible_pairs"]) == 0:
            continue
        field = fields[row["field_id"]]
        _, mask = load_field(field)
        contact = pick_contact(mask, field.id, seed=meta["selection_seed"])
        expected = [int(row[k]) for k in ("id_a", "id_b", "row", "column", "edges", "eligible_pairs")]
        if contact is None or [contact.a, contact.b, contact.crop[0].start, contact.crop[1].start,
                               contact.length, contact.n_eligible] != expected:
            raise ValueError(f"Selected contact differs from the audit for {field.id}")
        for name in ("seam_a", "seam_b", "flank_a", "flank_b", "remote"):
            if int(getattr(contact, name).sum()) != int(row[name + "_px"]):
                raise ValueError(f"Contact geometry differs for {field.id}")
        cropped = mask[contact.crop]
        contacts[field.id] = (contact, torch.from_numpy(condition(cropped))[None],
                              torch.from_numpy(condition(merge_pair(cropped, contact)))[None])
    if len(contacts) != meta["fields_scored"]:
        raise ValueError("Validation contact count differs from the audit")
    return contacts


@torch.inference_mode()
def _measure(model, contact, intact, merged):
    before = summarize_contact(model(intact)[0, 0].numpy(), contact)["gap"]
    after = summarize_contact(model(merged)[0, 0].numpy(), contact)["gap"]
    return before, after


def run(data, study, audit, output, cpu_python=None):
    start = perf_counter()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    contacts = _validation_contacts(data, audit)
    meta = read_json(audit / "audit.json")
    refs = {(int(r["repeat"]), r["field_id"]): r for r in _csv(audit / "contacts.csv")
            if r["arm"] == "C" and int(r["budget"]) == 10}
    reps = range(1, 4)
    if set(refs) != {(rep, field) for rep in reps for field in contacts}:
        raise ValueError("Incomplete audit reference measurements")
    rows, fits, summary = [], [], []
    draws = np.random.default_rng(713).integers(len(contacts), size=(5000, len(contacts)))
    with TemporaryDirectory(prefix="gan-contact-cross-") as tmp:
        scratch = Path(tmp)
        for rep in reps:
            src, fields, seed, cfg, original, cross = _spec(data, study, rep)
            key = (src / "renderer.pt").as_posix()
            if digest(study / key) != meta["renderer_sha256"][key]:
                raise ValueError(f"Renderer mismatch with validation audit for repeat {rep}")
            if cross == "cpu" and cpu_python:
                subprocess.run([str(cpu_python), "-m", "nuclei.contact_backend", "--refit", str(rep),
                                "--scratch", str(scratch), "--data", str(data), "--study", str(study)], check=True)
            else:
                _refit(data, study, rep, scratch)
            fits.append(read_json(scratch / f"r{rep}.json"))
            source_model = load_renderer(study / src / "renderer.pt", device="cpu")
            refit_model = load_renderer(scratch / f"r{rep}.pt", device="cpu")
            paired = []
            for field, args in contacts.items():
                ref = refs[rep, field]
                a, b = _measure(source_model, *args)
                if max(abs(a - float(ref["intact_gap"])), abs(b - float(ref["merged_gap"]))) > 1e-6:
                    raise ValueError(f"Original CPU replay differs from audit for repeat {rep}, field {field}")
                x, y = _measure(refit_model, *args)
                original_response = float(ref["intact_gap"]) - float(ref["merged_gap"])
                val = {original["device"]: original_response, cross: x - y}
                paired.append([val["cpu"], val["cuda"], val["cuda"] - val["cpu"]])
                rows.append({"repeat": rep, "seed": seed, "field_id": field, "source_backend": original["device"],
                             "refit_backend": cross, "source_intact_gap": a, "source_merged_gap": b,
                             "refit_intact_gap": x, "refit_merged_gap": y, "cpu_response": val["cpu"],
                             "cuda_response": val["cuda"], "cuda_minus_cpu": val["cuda"] - val["cpu"]})
            values = np.array(paired)
            means = values.mean(axis=0)
            lo, hi = np.quantile(values[draws, 2].mean(axis=1), [0.025, 0.975])
            summary.append({"repeat": rep, "seed": seed, "fields": len(contacts), "source_backend": original["device"],
                            "refit_backend": cross, "cpu_response": means[0], "cuda_response": means[1],
                            "cuda_minus_cpu": means[2], "delta_lo": lo, "delta_hi": hi})
            print(f"Repeat {rep} validation responses CPU {means[0]:.6f}, CUDA {means[1]:.6f}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "contacts.csv", rows)
    write_csv(output / "summary.csv", summary)
    write_json(output / "backend.json", {
        "arm": "C", "budget": 10, "split": "validation", "fields": len(contacts),
        "settings": read_json(study / "study.json")["config"]["training"],
        "training_sources_sha256": read_json(study / "study.json")["training_sources_sha256"],
        "source_study_sha256": digest(study / "study.json"), "audit_sha256": digest(audit / "audit.json"),
        "audit_contacts_sha256": digest(audit / "contacts.csv"), "audit_fields_sha256": digest(audit / "fields.csv"),
        "inference_hardware": hardware("cpu"), "field_bootstrap_draws": 5000, "field_bootstrap_seed": 713,
        "inference_threads": torch.get_num_threads(), "total_elapsed_seconds": perf_counter() - start, "fits": fits,
    })
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/bbbc039"))
    parser.add_argument("--study", type=Path, default=Path("results/bbbc039"))
    parser.add_argument("--audit", type=Path, default=Path("results/contact_audit"))
    parser.add_argument("--out", type=Path, default=Path("results/contact_backend"))
    parser.add_argument("--cpu-python", type=Path, help="Python with the CPU-only torch build and study dependencies")
    parser.add_argument("--refit", type=int, choices=(1, 2, 3), help=argparse.SUPPRESS)
    parser.add_argument("--scratch", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.refit is not None:
        if args.scratch is None:
            parser.error("A refit worker requires its temporary checkpoint directory")
        _refit(args.data, args.study, args.refit, args.scratch)
    else:
        print(run(args.data, args.study, args.audit, args.out, args.cpu_python))


if __name__ == "__main__":
    main()
