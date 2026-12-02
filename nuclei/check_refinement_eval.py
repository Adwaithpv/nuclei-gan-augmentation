"""Verify the paired refinement estimates and decisions from the saved field and pair counts."""

import argparse
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import fmean

import numpy as np

from .check_kromp_results import ENDPOINTS, check_number, require, rows
from .study import digest, read_json, write_json


def audit(folder, lock, out):
    metadata = read_json(folder / "evaluation.json")
    require(metadata["freeze_sha256"] == digest(lock), "Evaluation does not match its pre-scoring lock")
    design = read_json(lock)
    repeats = tuple(design["fixed_repeats"])
    data = rows(folder / "fields.csv")
    lookup = {(x["arm"], int(x["repeat"]), x["field_id"]): x for x in data}
    groups = {x["field_id"]: x["group"] for x in data}
    require(len(lookup) == len(data) and set(lookup) == set(product(("C", "R"), repeats, groups)),
            "Missing or duplicated field-fit rows")
    counts = defaultdict(Counter)
    transition = defaultdict(Counter)
    pair_sets = defaultdict(set)
    for x in rows(folder / "pairs.csv"):
        fid, rep, pair = x["field_id"], int(x["repeat"]), (int(x["a"]), int(x["b"]))
        require(groups[fid] == x["group"] and rep in repeats and pair[0] < pair[1] and
                pair not in pair_sets[fid, rep], "Inconsistent pair identity")
        pair_sets[fid, rep].add(pair)
        merged, matches = {}, {}
        for arm in ("C", "R"):
            m, n = int(x[arm + "_merged"]), int(x[arm + "_matches"])
            require(m in (0, 1) and n in (0, 1, 2), "Invalid pair result")
            merged[arm], matches[arm] = m, n
            counts[arm, rep, fid].update(pairs=1, merged=m, separated=int(n == 2),
                                         one_matched=int(n == 1), neither_matched=int(n == 0))
        if merged["C"] == merged["R"]:
            state = "both_merge" if merged["C"] else "neither_merge"
        else:
            src, dst = ("C", "R") if merged["C"] else ("R", "C")
            state = f"{src.lower()}_only_{('neither', 'one', 'both')[matches[dst]]}_{dst.lower()}"
        transition[rep, fid][state] += 1
    for key, record in lookup.items():
        require(all(int(record[k]) == counts[key][k] for k in
                    ("pairs", "merged", "separated", "one_matched", "neither_matched")), f"Pair marginals at {key}")
    for fid in groups:
        require(all(pair_sets[fid, rep] == pair_sets[fid, repeats[0]] for rep in repeats),
                f"Different reference pairs by repeat at {fid}")
    trans = rows(folder / "transitions.csv")
    require(len(trans) == len(groups)*len(repeats), "Transition coverage")
    for record in trans:
        state = transition[int(record["repeat"]), record["field_id"]]
        expected = dict(state, pairs=state.total(), c_only_merges=sum(n for k, n in state.items() if k.startswith("c_only")),
                        r_only_merges=sum(n for k, n in state.items() if k.startswith("r_only")))
        for key in record.keys() - {"field_id", "group", "repeat", "seed"}:
            require(int(record[key]) == expected.get(key, 0), f"Transition count {key} in {record['field_id']}")
    saved = {r["metric"]: r for r in rows(folder / "paired.csv")}
    require(set(saved) == set(ENDPOINTS), "Missing paired endpoint")
    group_names = sorted(set(groups.values()))
    calculated = {}
    draws, seed = design["bootstrap_draws"], design["bootstrap_seed"]
    for name, (top, bottom) in ENDPOINTS.items():
        by_group = defaultdict(list)
        for fid in sorted(groups):
            delta = []
            for rep in repeats:
                c, r = lookup["C", rep, fid], lookup["R", rep, fid]
                def ratio(row):
                    denom = int(row[bottom])
                    return int(row[top])/denom if denom else (1. if name == "instance_f1" else None)
                rv, cv = ratio(r), ratio(c)
                if rv is not None and cv is not None:
                    delta.append(rv - cv)
            require(len(delta) in (0, len(repeats)), f"Eligibility differs across fitted repeats at {fid}")
            if delta:
                by_group[groups[fid]].append(fmean(delta))
        effect = np.array([fmean(by_group[g]) for g in group_names if by_group[g]])
        rng = np.random.default_rng(seed)
        lo, hi = (np.quantile(rng.choice(effect, size=(draws,len(effect))).mean(1), [.025,.975])
                  if len(effect) > 1 else (None,None))
        rng = np.random.default_rng(seed)
        within = [rng.choice(vals, size=(draws,len(vals))).mean(1) for g in group_names if (vals := by_group[g])]
        field_lo, field_hi = np.quantile(np.mean(within, axis=0), [.025,.975]) if within else (None,None)
        for key, value in (("estimate", fmean(effect) if len(effect) else None), ("lo95",lo), ("hi95",hi),
                           ("within_group_lo95",field_lo), ("within_group_hi95",field_hi),
                           ("eligible_groups",len(effect)), ("eligible_fields",sum(map(len,by_group.values())))):
            check_number(saved[name][key], value, f"{name}/{key}")
        calculated[name] = (lo, hi)
    tails = [calculated["merge_rate"][1], calculated["separation_rate"][0], calculated["isolated_split_rate"][1]]
    verdict = ("inconclusive_missing_interval" if None in tails else
               "met" if tails[0] < 0 and tails[1] > 0 and tails[2] <= 0 else "not_demonstrated")
    require(read_json(folder / "decision.json")["strict_intersection"]["status"] == verdict, "Joint decision differs")
    result = {"fields": len(groups), "groups": len(group_names), "fit_rows": len(data),
              "pair_repeats": sum(len(v) for v in pair_sets.values()), "strict_decision": verdict,
              "freeze_sha256": digest(lock), "verifier_sha256": digest(Path(__file__)),
              "output_sha256": {k: digest(folder / k) for k in ("fields.csv","pairs.csv","paired.csv",
                                                                "transitions.csv","decision.json")}}
    write_json(out, result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--scores", type=Path, required=True)
    cli.add_argument("--freeze", type=Path, default=Path("results/contact_refinement/freeze.json"))
    args = cli.parse_args()
    print(audit(args.scores, args.freeze, args.scores / "audit.json"))
