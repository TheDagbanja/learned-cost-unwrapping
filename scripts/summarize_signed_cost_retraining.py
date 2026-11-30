"""Summarize completed C-band seeds and the matched-training wavelength factorial."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


SEEDS = (42, 43, 44)
CBAND = ("signed", "unsigned", "denet")
BANDS = ("C", "L")


def read_completed(directory, expected):
    with (directory / "per_scene.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    completed = json.loads((directory / "completed.json").read_text(encoding="utf-8"))
    if completed["test_observations"] != expected:
        raise ValueError(f"Unexpected test-set size in {directory}")
    return rows


def aligned_array(rows, keys, method, metric):
    selected = {key: float(row[metric]) for key, row in rows if row["method"] == method}
    if selected.keys() != set(keys) or sum(row["method"] == method for _, row in rows) != len(keys):
        raise ValueError(f"Incomplete or duplicate paired support for {method}")
    values = np.array([selected[key] for key in keys])
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite {metric} for {method}")
    return values


def tail(values):
    count = max(1, (values.shape[-1] + 19) // 20)
    worst = np.partition(values, values.shape[-1] - count, axis=-1)[..., -count:]
    return worst.mean(axis=-1)


def confidence(values):
    return np.quantile(values, [0.025, 0.975]).tolist()


def cband(root, seeds, count, draws, rng):
    scored = {}
    for seed in seeds:
        for arm in CBAND:
            for row in read_completed(root / "cband" / f"{arm}_{seed}", count):
                scored.setdefault(seed, []).append((row["scene"], row))
    keys = sorted({key for key, _ in scored[seeds[0]]})
    if len(keys) != count:
        raise ValueError("C-band scene count differs from the completed protocol")
    indices = rng.integers(len(keys), size=(draws, len(keys)))
    methods = ("signed", "cost_averaged", "probability_neutral", "trained_unsigned", "denet")
    rmse = {arm: np.array([aligned_array(scored[seed], keys, arm, "rmse") for seed in seeds])
            for arm in methods}
    summary = {}
    for arm, values in rmse.items():
        summary[arm] = {seed: {"mean_rmse": float(values[i].mean()),
                               "median_rmse": float(np.median(values[i])),
                               "p95_rmse": float(np.quantile(values[i], 0.95)),
                               "cvar95_rmse": float(tail(values[i])),
                               "severe_at_2pi": int((values[i] >= 2 * np.pi).sum()),
                               "mean_slip": float(aligned_array(scored[seed], keys, arm, "slip").mean())}
                        for i, seed in enumerate(seeds)}
    signed_bootstrap = tail(rmse["signed"][:, indices]).mean(axis=0)
    paired = {}
    for arm in methods[1:]:
        values = rmse[arm]
        by_seed = tail(values) - tail(rmse["signed"])
        bootstrap = tail(values[:, indices]).mean(axis=0) - signed_bootstrap
        paired[arm] = {"cvar95_reduction_rad": float(by_seed.mean()),
                       "by_seed_rad": by_seed.tolist(), "paired_scene_ci95": confidence(bootstrap)}
    return {"scenes": len(keys), "by_method_and_seed": summary, "signed_against_comparator": paired}


def factorial(root, seeds, fields, draws, rng):
    cells = {}
    for seed in seeds:
        for trained in BANDS:
            directory = root / "factorial" / f"{trained}_{seed}"
            for row in read_completed(directory, 4 * fields):
                group = (seed, trained, row["band"], row["regime"], row["density"])
                cells.setdefault(group, []).append((row["scene"], row))
    regimes = sorted({group[3] for group in cells})
    strata = sorted({group[4] for group in cells})
    if len(regimes) != 2 or "dense" not in strata:
        raise ValueError("Factorial is missing observation regimes or dense holdouts")
    summary = {}
    for density in strata:
        scenes = sorted({key for group, rows in cells.items() if group[4] == density for key, _ in rows})
        indices = rng.integers(len(scenes), size=(draws, len(scenes)))
        for test in BANDS:
            groups = {}
            per_regime = {}
            for trained in BANDS:
                gains = []
                for regime in regimes:
                    scores = {}
                    for method in ("signed", "cost_averaged"):
                        values = [aligned_array(cells[seed, trained, test, regime, density], scenes, method, "slip")
                                  for seed in seeds]
                        scores[method] = np.asarray(values)
                    benefit = 100 * (scores["cost_averaged"] - scores["signed"])
                    gains.append(benefit)
                    per_regime[f"{trained}:{regime}"] = {
                        "benefit_pp_by_seed": benefit.mean(axis=1).tolist(),
                        **{f"{method}_mean_slip_pct": float(100 * array.mean())
                           for method, array in scores.items()},
                    }
                groups[trained] = np.mean(gains, axis=0)
            contrast = groups["L"] - groups["C"]
            paired = contrast.mean(axis=0)
            summary[f"{test}:{density}"] = {
                "fields": len(scenes), "L_minus_C_training_interaction_pp": float(paired.mean()),
                "by_seed_pp": contrast.mean(axis=1).tolist(),
                "paired_field_ci95_pp": confidence(paired[indices].mean(axis=1)),
                "cells": per_regime,
            }
    return {"primary_cell": "L:dense", "cells": summary}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("study", choices=("cband", "factorial"))
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--test-fields", type=int, default=1000)
    parser.add_argument("--draws", type=int, default=10_000)
    args = parser.parse_args()
    summarize = cband if args.study == "cband" else factorial
    report = summarize(args.root, args.seeds, args.test_fields, args.draws, np.random.default_rng(20261128))
    output = args.root / f"{args.study}_report.json"
    temp = output.with_suffix(".partial")
    temp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temp.replace(output)
    print(output)
