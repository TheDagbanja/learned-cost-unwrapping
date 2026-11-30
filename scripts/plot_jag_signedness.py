"""Render the two JAG signedness figures from the released summaries."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("paper_results/jag_submission/retraining"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root, out = args.results, args.out
    out.mkdir(parents=True, exist_ok=True)
    cband = json.loads((root / "cband_report.json").read_text(encoding="utf-8"))
    factorial = json.loads((root / "factorial_report.json").read_text(encoding="utf-8"))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    ink, teal, blue, orange = "#142e43", "#087363", "#415e8b", "#ae4f23"

    rows = cband["by_method_and_seed"]
    labels = {"signed": "Signed", "trained_unsigned": "Trained unsigned",
              "probability_neutral": "Probability-neutral", "denet": "DENet"}
    arms = list(labels)
    colors = dict(zip(arms, [teal, orange, orange, blue]))
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.15, 2.17), layout="constrained",
                                      gridspec_kw={"width_ratios": [1.12, 1]})
    for y, method in enumerate(arms[::-1]):
        values = [v["cvar95_rmse"] for v in rows[method].values()]
        left.scatter(values, y + np.array([-.15, 0, .15]), color=colors[method],
                     s=19, edgecolors="white", linewidths=.5, zorder=3)
    left.set(yticks=range(len(arms)), yticklabels=[labels[m] for m in arms[::-1]],
             xlabel="Tail RMSE by seed (rad)", ylim=(-.48, 3.48), xlim=(2.4, 6.5))
    left.set_title("(a) CVaR$_{95}$ by seed", loc="left", color=ink, fontweight="bold", fontsize=10)
    for y, method in enumerate(arms[:0:-1]):
        item = cband["signed_against_comparator"][method]
        center = item["cvar95_reduction_rad"]
        lo, hi = item["paired_scene_ci95"]
        right.errorbar(center, y, xerr=[[center-lo], [hi-center]], fmt="o",
                       color=colors[method], capsize=3, ms=4.5, zorder=3)
    right.axvline(0, color="#727c84", lw=.9)
    right.set(yticks=range(len(arms)-1), yticklabels=[labels[m] for m in arms[:0:-1]],
              xlabel="Reduction with signed costs (rad)", ylim=(-.45, 2.45), xlim=(-.35, 6.2))
    right.set_title("(b) Paired tail reduction", loc="left", color=ink, fontweight="bold", fontsize=10)
    for ax in (left, right):
        ax.grid(axis="x", color="#e1e7e9", linewidth=.7)
        ax.tick_params(axis="y", length=0)
        ax.set_axisbelow(True)
    fig.savefig(out / "fig_cband_signedness_replicated.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.05, 2.40), layout="constrained")
    cells = factorial["cells"]["L:dense"]["cells"]
    order = ("C:higher", "C:lower", "L:higher", "L:lower")
    names = ("C training · higher coherence", "C training · lower coherence",
             "L training · higher coherence", "L training · lower coherence")
    for y, name in zip((3, 2, .7, -.3), order):
        v = cells[name]
        signed, neutral = (v[f"{m}_mean_slip_pct"] for m in ("signed", "cost_averaged"))
        ax.hlines(y, signed, neutral, color="#8ca1aa", lw=1.2, zorder=2)
        ax.scatter(signed, y, color=teal, marker="o", s=27, zorder=3,
                   label="Signed" if y == 3 else None)
        ax.scatter(neutral, y, color=orange, marker="s", s=25, zorder=3,
                   label="Cost-averaged" if y == 3 else None)
    for band, y in (("C", 2.5), ("L", .2)):
        gain = np.mean([q for key, value in cells.items() if key.startswith(band)
                        for q in value["benefit_pp_by_seed"]])
        ax.text(.298, y, f"{gain:.3f} pp", va="center", ha="right", fontsize=8, color=ink)
    ax.axhline(1.33, color="#dae1e5", lw=.8)
    ax.set(yticks=(3, 2, .7, -.3), yticklabels=names,
           xticks=[.0, .05, .10, .15, .20, .25],
           xlabel="Modal-aligned slipped pixels (%)", ylim=(-.7, 3.45), xlim=(-.004, .305))
    ax.tick_params(axis="y", length=0, labelsize=8)
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(axis="x", color="#e1e7e9", linewidth=.7)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(.48, 1.22), ncol=2, frameon=False,
              handletextpad=.25, columnspacing=.9, fontsize=8)
    fig.savefig(out / "fig_matched_wavelength_dense.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
