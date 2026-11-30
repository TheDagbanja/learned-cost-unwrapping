"""Summarize the paired dense-scene replay and plot the crossed comparison."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scripts.verify_lbdlpu_slip_alignment import ARMS, CONVENTIONS


def summarize(folder):
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    if report["maximum_published_slip_discrepancy_pp"] >= 0.001:
        raise ValueError("Replay does not reproduce the original mean-aligned scores")
    with (folder / "per_scene.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    keys = {(row["scene"], row["run"], row["arm"]): row for row in rows}
    scenes = sorted({row["scene"] for row in rows})
    runs = ["source3", *sorted({row["run"] for row in rows} - {"source3"})]
    if len(scenes) != 275 or len(runs) != 4 or len(keys) != len(rows) != 2200:
        raise ValueError("Expected two arms of four checkpoints across 275 paired scenes")
    indices = np.random.default_rng(20261128).integers(len(scenes), size=(10_000, len(scenes)))

    def effect(values):
        interval = np.quantile(values[indices].mean(axis=1), [0.025, 0.975])
        return {"mean": float(values.mean()), "ci95": interval.tolist()}

    results = {}
    for metric in CONVENTIONS:
        neutral, signed = (
            100 * np.array([[float(keys[scene, run, arm][metric]) for scene in scenes] for run in runs])
            for arm in ARMS
        )
        gains = neutral - signed
        adapted = gains[1:].mean(axis=0)
        results[metric] = {
            "adapted": {"neutral": float(neutral[1:].mean()), "signed": float(signed[1:].mean()),
                        "benefit": effect(adapted), "interaction": effect(adapted - gains[0])},
            "runs": {run: {"neutral": float(neutral[i].mean()), "signed": float(signed[i].mean()),
                           "benefit": effect(gains[i]), "interaction": effect(gains[i] - gains[0])}
                     for i, run in enumerate(runs)},
        }
    results["rounded_reference_disagreement_pixels"] = sum(
        int(row["rounded_reference_disagreement_pixels"]) for row in rows
    )
    (folder / "paired_intervals.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


def plot(results, out):
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
    figure, axes = plt.subplots(1, 2, figsize=(3.55, 1.91), sharey=True)
    figure.subplots_adjust(left=0.245, right=0.992, top=0.88, bottom=0.29, wspace=0.15)
    for axis, endpoint, title in zip(axes, ("benefit", "interaction"),
                                     ("Adapted benefit", "Adaptation interaction")):
        axis.set_title(title, fontsize=8)
        axis.axvline(0, color="#777777", linewidth=0.7)
        for group, (clean, lift) in enumerate(zip(("mean_aligned", "clean_anchored", "clean_modal"),
                                                 ("lift_mean_aligned", "anchored", "modal_aligned"))):
            for key, dy, marker, color, label in (
                (clean, 0.13, "o", "#155286", "Clean phase"),
                (lift, -0.13, "s", "#a7441b", "Observation-congruent lift"),
            ):
                item = results[key]["adapted"][endpoint]
                mean, (lo, hi) = item["mean"], item["ci95"]
                axis.errorbar(mean, 2 - group + dy, xerr=[[mean - lo], [hi - mean]], fmt=marker,
                              color=color, capsize=1.8, markersize=3, linewidth=0.9,
                              label=label if group == 0 else None)
        axis.set_xlim(-2, 29)
        axis.set_xticks((0, 10, 20))
        axis.tick_params(length=2.5)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.grid(axis="x", color="#e1e1e1", linewidth=0.5)
    axes[0].set_yticks([2, 1, 0], ["Mean phase", "Fixed anchor", "Modal integer"])
    axes[0].tick_params(axis="y", length=0)
    axes[1].tick_params(axis="y", length=0)
    figure.supxlabel("Difference in slipped-pixel fraction (percentage points)", y=0.115, fontsize=7)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncols=2, frameon=False,
                  fontsize=7, columnspacing=1.1, handletextpad=0.3)
    figure.savefig(out)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    plot(summarize(args.folder), args.out)
