"""Replay a foreground-preserving merge on the frozen BBBC039 renderers."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from .contact_analysis import analyze
from .contacts import merge_pair, pick_contact, summarize_contact
from .data import load_field
from .study import digest, published_fields, read_json, run_matrix, write_json
from .training import load_renderer
from .transforms import condition


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def example_figure(path, field_id, image, intact, merged, contact, original_maps, merged_maps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    union = (original_maps[0] > 0)
    ys, xs = np.where(contact.flank | contact.seam)
    box = tuple(slice(max(0, v.min() - 14), min(n, v.max() + 15))
                for v, n in zip((ys, xs), image.shape))
    fig, axes = plt.subplots(2, 3, figsize=(9, 6), constrained_layout=True)
    for ax in axes.ravel():
        ax.set_axis_off()
    axes[0, 0].imshow(image[box], cmap="gray", vmin=0, vmax=1)
    axes[0, 0].set_title("Real fluorescence")
    for ax, maps, title in zip(axes[0, 1:], (original_maps, merged_maps),
                               ("Two instance IDs", "One instance ID")):
        canvas = np.repeat((0.18 * union + 0.60 * maps[2])[..., None], 3, axis=2)
        canvas[maps[1] > 0] = (1, 0.82, 0.2)
        ax.imshow(canvas[box])
        ax.set_title(title)
    for ax, picture, title in zip(axes[1, :2], (intact, merged),
                                  ("Intact rendering", "Merged rendering")):
        ax.imshow(picture[box], cmap="gray", vmin=0, vmax=1)
        ax.set_title(title)
    difference = (intact - merged)[box]
    limit = max(float(np.abs(difference).max()), 1e-6)
    delta = axes[1, 2].imshow(difference, cmap="RdBu_r", vmin=-limit, vmax=limit)
    axes[1, 2].set_title("Intact minus merged")
    fig.colorbar(delta, ax=axes[1, 2], shrink=0.8, format="%.3f")
    fig.suptitle(f"One annotated contact · boundary GAN · 10 training fields · repeat 1\n{field_id}",
                 fontsize=10)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def frozen_renderers(study):
    lock = read_json(study / "frozen.json")
    if lock["study_sha256"] != digest(study / "study.json"):
        raise ValueError("Frozen study configuration differs from its recorded checksum")
    config = read_json(study / "study.json")["config"]
    models, hashes = [], {}
    for run in run_matrix(config, "main"):
        if run.arm == "A":
            continue
        key = (run.path / "renderer.pt").as_posix()
        hashes[key] = digest(study / key)
        if hashes[key] != lock["sha256"][key]:
            raise ValueError(f"Renderer checksum mismatch for {key}")
        models.append((run, load_renderer(study / key, "cpu")))
    return models, hashes


@torch.inference_mode()
def run_audit(data_dir, study, output):
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    models, hashes = frozen_renderers(study)
    fields = sorted((f for f in published_fields(data_dir) if f.split == "validation"), key=lambda f: f.id)
    coverage, rows = [], []
    example_id = None
    for field in fields:
        image, mask = load_field(field)
        contact = pick_contact(mask, field.id)
        record = {"field_id": field.id, "eligible_pairs": 0, **dict.fromkeys(
            ("id_a", "id_b", "row", "column", "edges", "seam_a_px", "seam_b_px",
             "flank_a_px", "flank_b_px", "remote_px"))}
        coverage.append(record)
        if contact is None:
            continue
        record.update(eligible_pairs=contact.n_eligible, id_a=contact.a, id_b=contact.b,
                      row=contact.crop[0].start, column=contact.crop[1].start, edges=contact.length)
        for name in ("seam_a", "seam_b", "flank_a", "flank_b", "remote"):
            record[name + "_px"] = int(getattr(contact, name).sum())

        labels = mask[contact.crop]
        observation = image[contact.crop]
        changed = merge_pair(labels, contact)
        original_maps, changed_maps = condition(labels), condition(changed)
        renamed = np.where(labels > 0, int(labels.max()) + 1 - labels, 0)
        if not np.array_equal(original_maps, condition(renamed)):
            raise ValueError(f"Encoding depends on the numerical label IDs in {field.id}")
        if not np.array_equal(original_maps[0], changed_maps[0]):
            raise ValueError(f"Foreground changed in {field.id}")
        binary, merged_binary = condition(labels, "binary"), condition(changed, "binary")
        inputs = {"binary": (binary, merged_binary), "boundary": (original_maps, changed_maps)}
        real = summarize_contact(observation, contact)
        for run, model in models:
            x, y = inputs[model.conditioning]
            intact = model(torch.from_numpy(x)[None])[0, 0].numpy()
            merged = model(torch.from_numpy(y)[None])[0, 0].numpy()
            difference = np.abs(intact - merged)
            if run.arm == "B" and np.any(difference):
                raise ValueError(f"Binary-input control produced different images in {field.id}")
            before, after = summarize_contact(intact, contact), summarize_contact(merged, contact)
            row = {"field_id": field.id, "budget": run.budget, "repeat": run.repeat, "arm": run.arm}
            for prefix, values in (("real", real), ("intact", before), ("merged", after)):
                for name in ("gap", "seam", "flank"):
                    row[f"{prefix}_{name}"] = values[name]
            row["remote_abs_delta"] = float(difference[contact.remote].mean()) if contact.remote.any() else None
            row["max_abs_delta"] = float(difference.max())
            rows.append(row)
            if example_id is None and (run.budget, run.repeat, run.arm) == (10, 1, "C"):
                example_id = field.id
                example_figure(output / "contact_example.png", field.id, observation, intact, merged,
                               contact, original_maps, changed_maps)
    write_csv(output / "fields.csv", coverage)
    if not rows:
        raise ValueError("No eligible field contacts were found")
    write_csv(output / "contacts.csv", rows)
    analyze(output / "contacts.csv", output, bootstrap=5000, seed=713)
    write_json(output / "audit.json", {
        "dataset": "BBBC039v1", "split": "validation", "fields_considered": len(fields),
        "fields_scored": sum(r["eligible_pairs"] > 0 for r in coverage),
        "eligible_pairs": sum(r["eligible_pairs"] for r in coverage), "measurements": len(rows),
        "selection_seed": 2026, "bootstrap_seed": 713, "draws": 5000,
        "example_field": example_id, "example_selection": "first eligible field by ID",
        "torch": str(torch.__version__), "inference_device": "cpu", "renderer_sha256": hashes,
    })
    print(f"Measured {len(rows)} paired renderings; wrote results to {output}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data/bbbc039"))
    cli.add_argument("--study", type=Path, default=Path("results/bbbc039"))
    cli.add_argument("--out", type=Path, default=Path("results/contact_audit"))
    args = cli.parse_args()
    run_audit(args.data, args.study, args.out)


if __name__ == "__main__":
    main()
