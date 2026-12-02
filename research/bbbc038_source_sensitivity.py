"""Descriptive BBBC038 results by strength of source evidence and isolated split transitions."""

import argparse
import csv
from collections import Counter
from pathlib import Path
from statistics import mean


def rows(path):
    with path.open(encoding="utf8", newline="") as fh:
        return list(csv.DictReader(fh))


def write(path, records):
    with path.open("w", encoding="utf8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def run(results, provenance):
    estimates, transitions = [], []
    for stage in ("stage1", "stage2"):
        strict = "verified_independent_fluorescence"
        cohort_dir = provenance if stage == "stage1" else provenance / stage
        scores = results / ("all_labeled" if stage == "stage1" else "all_labeled_stage2")
        eligible = {r["id"]: r["source_project"] for r in rows(cohort_dir / "manifest.csv") if r["eligible"] == "1"}
        named = {r["project"] for r in rows(cohort_dir / "projects.csv") if r["stain"].strip()}
        panels = {"verified_fluorescence": set(eligible), "explicit_stain": {f for f, p in eligible.items() if p in named}}
        if stage == "stage1":
            direct = rows(provenance / "bbbc018_original_matches.csv")
            panels["matched_original_crop"] = {r["field_id"] for r in direct}
        effects = rows(results / "analysis" / stage / "source_projects.csv")
        isolated = rows(scores / "isolated.csv")
        for name, ids in panels.items():
            projects = {eligible[f] for f in ids}
            # The source-evidence criteria select complete projects. A partial project
            # would require recomputing its mean from the selected fields.
            if ids != {f for f, p in eligible.items() if p in projects}:
                raise ValueError("Source evidence panel contains a partial project")
            splits = Counter((r["C_split"], r["R_split"]) for r in isolated if r["field_id"] in ids)
            base = {"stage": stage, "source_evidence": name, "fields": len(ids), "source_projects": len(projects)}
            transitions.append({**base, "isolated_fit_observations": sum(splits.values()),
                                "new_splits": splits["0", "1"], "avoided_splits": splits["1", "0"],
                                "split_by_both": splits["1", "1"], "split_by_neither": splits["0", "0"]})
            for metric in ("merge_rate", "separation_rate", "isolated_split_rate"):
                selected = [r for r in effects if r["cohort"] == strict and r["source_project"] in projects
                            and r["metric"] == metric and r["arm"] == "R-C"]
                estimates.append({**base, "metric": metric, "projects_with_denominator": len(selected),
                                  "eligible_fields": sum(int(r["eligible_fields"]) for r in selected),
                                  "refined_minus_baseline_pp": 100 * mean(float(r["estimate"]) for r in selected)})
    write(results / "analysis" / "source_evidence.csv", estimates)
    write(results / "analysis" / "isolated_split_changes.csv", transitions)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=Path("results/contact_refinement/bbbc038"))
    cli.add_argument("--provenance", type=Path, default=Path("results/bbbc038_provenance"))
    args = cli.parse_args()
    run(args.results, args.provenance)
