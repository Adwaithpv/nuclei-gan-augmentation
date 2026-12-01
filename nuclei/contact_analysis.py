"""Paired, field-level summaries of interventions on frozen validation renderers."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


_INTENSITIES = ("real_gap", "intact_gap", "merged_gap", "intact_seam", "merged_seam",
                "intact_flank", "merged_flank")
_MEASURES = ("response", "real_gap", "intact_gap", "merged_gap", "gap_mae", "seam_delta",
             "flank_delta", "intact_seam", "merged_seam", "intact_flank", "merged_flank",
             "remote_abs_delta")
_ARMS = {"B": "Binary GAN (control)", "C": "Boundary GAN", "D": "Reconstruction"}


def _read_contacts(path):
    tables = defaultdict(dict)
    required = {"budget", "repeat", "arm", "field_id", "remote_abs_delta", *_INTENSITIES}
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing contact columns {sorted(missing)}")
        for line, row in enumerate(reader, 2):
            try:
                budget, repeat = int(row["budget"]), int(row["repeat"])
                arm, field = row["arm"].strip(), row["field_id"].strip()
                if min(budget, repeat) < 1 or arm not in _ARMS or not field:
                    raise ValueError("Invalid budget, repeat, arm or field ID")
                if "split" in row and row["split"] != "validation":
                    raise ValueError("Contact analysis requires validation observations")
                values = {k: float(row[k]) for k in _INTENSITIES}
                if not np.isfinite(list(values.values())).all():
                    raise ValueError("Intensity values must be finite")
                for layout in ("intact", "merged"):
                    gap = values[f"{layout}_flank"] - values[f"{layout}_seam"]
                    if not np.isclose(gap, values[f"{layout}_gap"], rtol=0, atol=2e-6):
                        raise ValueError(f"{layout}_gap must equal {layout}_flank minus {layout}_seam")
                remote = row["remote_abs_delta"].strip()
                if remote and (not np.isfinite(float(remote)) or float(remote) < 0):
                    raise ValueError("Remote absolute change must be nonnegative and finite")
                values["remote_abs_delta"] = float(remote) if remote else np.nan
                values["response"] = values["intact_gap"] - values["merged_gap"]
                values["gap_mae"] = abs(values["intact_gap"] - values["real_gap"])
                values["seam_delta"] = values["intact_seam"] - values["merged_seam"]
                values["flank_delta"] = values["intact_flank"] - values["merged_flank"]
                if arm == "B":
                    changes = [values[k] for k in ("response", "seam_delta", "flank_delta")]
                    if remote:
                        changes.append(values["remote_abs_delta"])
                    if np.max(np.abs(changes)) > 2e-6:
                        raise ValueError("Binary structural control changed under the same-foreground merge")
                table = tables[(budget, arm, repeat)]
                if field in table:
                    raise ValueError("Duplicate field within a frozen fit")
                table[field] = values
            except (TypeError, ValueError, AttributeError) as err:
                raise ValueError(f"Invalid contact row {line}: {err}") from err
    if not tables:
        raise ValueError("No eligible validation field observations")
    return tables


def _validate_design(tables):
    first = next(iter(tables.values()))
    fields = sorted(first)
    fits = defaultdict(list)
    for (budget, arm, rep), rows in sorted(tables.items()):
        if rows.keys() != first.keys():
            raise ValueError("Every frozen fit must contain the same eligible fields")
        for field in fields:
            if not np.isclose(rows[field]["real_gap"], first[field]["real_gap"], rtol=0, atol=1e-6):
                raise ValueError(f"Real reference gap differs between fits for {field}")
            if np.isnan(rows[field]["remote_abs_delta"]) != np.isnan(first[field]["remote_abs_delta"]):
                raise ValueError(f"Remote-region eligibility differs between fits for {field}")
        fits[(budget, arm)].append(rep)
    for budget in {budget for budget, arm in fits}:
        repeats = {tuple(reps) for (n, arm), reps in fits.items() if n == budget}
        if len(repeats) != 1:
            raise ValueError(f"Arms at budget {budget} must use the same repeats")
    return fields, fits


def _mean(values):
    values = values[np.isfinite(values)]
    return float(values.mean()) if len(values) else None


def _estimates(field_values, draws):
    """All measures share bootstrap field indices, including paired arm differences."""
    summary = {}
    for metric, values in field_values.items():
        summary[metric] = _mean(values)
        if summary[metric] is None:
            low, high = None, None
        else:
            sample = values[draws]
            counts = np.isfinite(sample).sum(axis=1)
            valid = counts > 0
            estimates = np.nansum(sample[valid], axis=1) / counts[valid]
            low, high = np.quantile(estimates, [0.025, 0.975]) if len(estimates) else (None, None)
        summary[metric + "_lo"], summary[metric + "_hi"] = low, high
    return summary


def _correlation(real, intact):
    if len(real) < 3 or np.ptp(real) <= 1e-12 or np.ptp(intact) <= 1e-12:
        return None
    return float(np.corrcoef(real, intact)[0, 1])


def _write_table(path, rows, header):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else header)
        writer.writeheader()
        writer.writerows(rows)


def _response_figure(path, rows, by_field):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    ink, teal, orange = "#192e3d", "#007e80", "#b15516"
    labels = [f"{r['budget']} fields  ·  {_ARMS[r['arm']]}" for r in rows]
    height = max(4.1, 2.35 + 0.52 * len(rows))
    fig, (effect, fidelity) = plt.subplots(1, 2, figsize=(10.8, height), sharey=True)
    fig.subplots_adjust(left=0.24, right=0.98, bottom=1.0 / height,
                        top=1 - 0.95 / height, wspace=0.23)
    first = rows[0]
    fidelity.axvspan(first["real_gap_lo"], first["real_gap_hi"], color=orange, alpha=0.12, zorder=0)
    fidelity.axvline(first["real_gap"], color=orange, lw=1.5, ls="--", zorder=1)
    jitter = np.random.default_rng(42)
    for i, row in enumerate(rows):
        values = by_field[row["budget"], row["arm"]]["response"]
        effect.scatter(values, i + jitter.uniform(-0.16, 0.16, len(values)), color="#647b88",
                       alpha=0.45, s=10, linewidth=0)
        for ax, measure in [(effect, "response"), (fidelity, "intact_gap")]:
            ax.plot([row[measure + "_lo"], row[measure + "_hi"]], [i, i],
                    color=ink, lw=2.2, solid_capstyle="round")
            ax.scatter(row[measure], i, s=46, color=teal, edgecolor="white", linewidth=0.6, zorder=3)
    for ax in (effect, fidelity):
        ax.axvline(0, lw=0.8, color="#939fa5", zorder=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="y", lw=0.6, alpha=0.4)
        ax.set_axisbelow(True)
        ax.ticklabel_format(axis="x", style="sci", scilimits=(-3, 3), useOffset=False)
        ax.set_ylim(len(rows) - 0.45, -0.55)
    effect.set_yticks(range(len(rows)), labels)
    effect.set_title("Response to merging the labels", color=ink, fontsize=12)
    effect.set_xlabel("Intact gap minus merged gap")
    fidelity.set_title("Gap at the intact contact", color=ink, fontsize=12)
    fidelity.set_xlabel("Flank minus seam intensity")
    legend = [Line2D([], [], marker="o", ms=4, ls="", color="#647b88", label="Field mean"),
              Line2D([], [], marker="o", lw=2, color=ink, markerfacecolor=teal, markeredgecolor="white",
                     label="Renderer mean and 95% field interval"),
              Line2D([], [], ls="--", color=orange, label="Real-image mean and 95% band")]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.52, 0.025), frameon=False,
               ncol=3, fontsize=9)
    fig.suptitle(f"Fluorescence across contacting nuclei in {first['field_count']} validation fields",
                 color=ink, weight="bold", fontsize=14, y=1 - 0.13 / height)
    fig.savefig(path, dpi=250, bbox_inches="tight", facecolor="white", pad_inches=0.12)
    plt.close(fig)


def analyze(csv_path, out_dir, bootstrap=5000, seed=713):
    """Estimate repeat-averaged responses conditional on the fitted renderers.

    Each input observation summarizes one eligible validation field for a single
    fit. Gap MAE takes absolute errors before averaging fits. Structural binary
    responses are audited. Remote-region differences may be blank when unavailable.
    """
    if type(bootstrap) is not int or bootstrap < 1:
        raise ValueError("bootstrap must be a positive integer")
    tables = _read_contacts(csv_path)
    fields, fits = _validate_design(tables)
    draws = np.random.default_rng(seed).integers(len(fields), size=(bootstrap, len(fields)))
    summary, seeds, contrasts, by_field = [], [], [], {}
    for (budget, arm), repeats in sorted(fits.items()):
        stacked = {}
        for k in _MEASURES:
            stacked[k] = np.array([[tables[budget, arm, r][field][k] for field in fields]
                                   for r in repeats])
        field_means = {k: a.mean(axis=0) for k, a in stacked.items()}
        by_field[budget, arm] = field_means
        metadata = {"budget": budget, "arm": arm, "field_count": len(fields),
                    "remote_field_count": int(np.isfinite(field_means["remote_abs_delta"]).sum())}
        for i, repeat in enumerate(repeats):
            seeds.append({**metadata, "repeat": repeat, **{k: _mean(a[i]) for k, a in stacked.items()},
                          "real_intact_pearson": _correlation(stacked["real_gap"][i], stacked["intact_gap"][i])})
        summary.append({**metadata, "repeat_count": len(repeats), "bootstrap_draws": bootstrap,
                        "bootstrap_seed": seed, **_estimates(field_means, draws),
                        "real_intact_pearson": _correlation(field_means["real_gap"], field_means["intact_gap"])})
    for budget in sorted({b for b, arm in fits}):
        for arm, control in [("C", "D"), ("C", "B"), ("D", "B")]:
            if (budget, arm) not in fits or (budget, control) not in fits:
                continue
            a, b = by_field[budget, arm], by_field[budget, control]
            differences = {k: a[k] - b[k] for k in
                           ("response", "intact_gap", "gap_mae", "seam_delta", "flank_delta", "remote_abs_delta")}
            contrasts.append({"budget": budget, "comparison": f"{arm}-{control}",
                              "field_count": len(fields), "repeat_count": len(fits[budget, arm]),
                              "remote_field_count": int(np.isfinite(differences["remote_abs_delta"]).sum()),
                              "bootstrap_draws": bootstrap, "bootstrap_seed": seed,
                              **_estimates(differences, draws)})
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    _write_table(output / "summary.csv", summary, [])
    _write_table(output / "per_seed.csv", seeds, [])
    _write_table(output / "paired.csv", contrasts, ["budget", "comparison", "field_count", "repeat_count", "response"])
    _response_figure(output / "contact_response.png", summary, by_field)
    return output
