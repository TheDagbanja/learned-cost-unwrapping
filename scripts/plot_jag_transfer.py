"""Build the JAG transfer figures from the archived scene and tile results."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


TEAL = "#087363"
BLUE = "#285B82"
OCHRE = "#A54F20"
GRAY = "#687783"
INK = "#142E43"
SEEDS = (42, 43, 44)
MARKERS = ("o", "s", "^")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def finish(fig, out, name):
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", pad_inches=.06)
    plt.close(fig)


def panel(ax, letter, title):
    ax.set_title(f"{letter}  {title}", loc="left", fontweight="bold", color=INK)
    ax.grid(axis="y", color="#D9E2E7", linewidth=.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def cband_figure(root, out):
    selected = read_json(root / "snaphu_selection.json")["selected_method"]
    rows = read_csv(root / "test" / "fair_benchmark_test_per_scene.csv")
    methods = (
        ("learned signed cost + MCF", "Learned cost", TEAL),
        (selected, "Calibrated SNAPHU", BLUE),
        ("DENet cost + shared MCF", "DENet + MCF", OCHRE),
        ("unit-cost MCF", "Unit MCF", GRAY),
    )
    grouped = defaultdict(dict)
    for row in rows:
        if row["method"] in {name for name, _, _ in methods}:
            indexed = grouped[row["method"]]
            if row["scene_index"] in indexed:
                raise ValueError("Duplicate scene in the C-band benchmark")
            indexed[row["scene_index"]] = float(row["rmse"])
    ids = sorted(grouped[selected], key=int)
    if len(ids) != 1000 or any(set(grouped[name]) != set(ids) for name, _, _ in methods):
        raise ValueError("C-band methods must be evaluated on the same 1,000 scenes")
    fig, axes = plt.subplots(1, 2, figsize=(7.35, 2.8), layout="constrained")
    ax = axes[0]
    panel(ax, "a", "Upper error tail")
    for name, label, color in methods:
        values = np.sort(list(grouped[name].values()))
        survival = np.arange(len(values), 0, -1) / len(values)
        ax.step(values, survival, where="pre", color=color, label=label)
    ax.axvline(2*np.pi, color=INK, linewidth=.8, linestyle=":")
    ax.set(xscale="log", yscale="log", xlim=(.75, 140), ylim=(.0009, 1.1),
           xlabel="Aligned scene RMSE (rad)", ylabel="Fraction of scenes at or above")

    ax = axes[1]
    panel(ax, "b", "Paired scene improvement")
    learned = np.asarray([grouped[methods[0][0]][key] for key in ids])
    control = np.asarray([grouped[selected][key] for key in ids])
    ax.plot([.45, 145], [.45, 145], color=GRAY, linestyle=":", linewidth=.9)
    ax.scatter(control, learned, color=TEAL, s=10, alpha=.52, edgecolors="none")
    ax.set(xscale="log", yscale="log", xlim=(.45, 145), ylim=(.45, 145),
           xlabel="Calibrated SNAPHU RMSE (rad)", ylabel="Learned-cost RMSE (rad)")
    ax.set_aspect("equal")
    axes[0].legend(frameon=False, fontsize=7)
    finish(fig, out, "fig_cband_paired_tail")


def lbdlpu_figure(root, out):
    comparison = read_json(root / "comparison.json")["by_seed"]
    report = read_json(root / "test" / "report.json")
    methods = {(r["run"], r["method"], r["group"]): r for r in report["summary"]}
    fig, axes = plt.subplots(2, 2, figsize=(7.35, 4.8), layout="constrained")
    for ax, title, group, metric, label, is_percent in (
        (axes[0, 0], "a  Smooth scenes", "smooth", "cvar95", "CVaR$_{95}$ RMSE (rad)", False),
        (axes[0, 1], "b  Dense scenes", "dense", "cat_slip_005", "Scenes with ≥5% slipped pixels", True),
    ):
        panel(ax, *title.split("  ", 1))
        for seed, marker, color in zip(SEEDS, MARKERS, (TEAL, BLUE, OCHRE)):
            row = comparison[str(seed)]["phase_comparisons"][f"difficulty/{group}"]["methods"]["signed"]
            values = [row[target][metric] for target in ("released", "observed-congruent")]
            ax.plot([0, 1], values, color=color, marker=marker, markersize=4.5, label=f"Seed {seed}")
        ax.set(xlim=(-.18, 1.18), xticks=[0, 1], xticklabels=["Released", "Observation-congruent"], ylabel=label)
        if is_percent:
            ax.set_ylim(.35, 1.05)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        else:
            ax.legend(loc="upper right", frameon=False, fontsize=8)

    for ax, letter, title, metric, label in (
        (axes[1, 0], "c", "Dense-scene failure extent", "slip", "Mean slipped-pixel fraction"),
        (axes[1, 1], "d", "Dense-scene upper tail", "cvar95", "CVaR$_{95}$ RMSE (rad)"),
    ):
        panel(ax, letter, title)
        group = "difficulty/dense"
        positions = (0, 1)
        frozen = [methods["source3", mode, group][metric] for mode in ("neutral_cost", "signed")]
        ax.plot(positions, frozen, "--o", color=GRAY, label="Frozen C-band")
        snaphu = methods["baseline", "snaphu", group][metric]
        ax.axhline(snaphu, color=BLUE, linestyle=":", label="Calibrated SNAPHU")
        for offset, seed, marker in zip((-.045, 0, .045), SEEDS, MARKERS):
            values = [methods[f"adapted3_seed{seed}", mode, group][metric]
                      for mode in ("neutral_cost", "signed")]
            ax.plot(np.asarray(positions) + offset, values, color=TEAL, marker=marker, markersize=4.5)
        ax.set(xlim=(-.18, 1.18), xticks=positions, xticklabels=["Cost-averaged", "Signed"], ylabel=label)
        if metric == "slip":
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.set_ylim(.32, .65)
        else:
            handles, labels = ax.get_legend_handles_labels()
            handles.append(Line2D([], [], color=TEAL, marker="o"))
            ax.legend(handles, labels + ["L-band adapted"], frameon=False, fontsize=8, loc="lower left")
            ax.set_ylim(3.1, 6.7)
    finish(fig, out, "fig_lbdlpu_operating_limits")


def uavsar_figure(root, out, corrected_napa=None):
    gulf = read_csv(root / "gulf_8x3" / "injection.csv")
    napa_root = corrected_napa or root / "napa_12"
    napa = read_csv(napa_root / "station_pairs.csv")
    stations = read_csv(napa_root / "station_audit.csv")
    fig, axes = plt.subplots(2, 2, figsize=(7.35, 5.6), layout="constrained")
    ax = axes[0, 0]
    panel(ax, "a", "Gulf Coast · fixed injection")
    groups = [(r, m) for r, m in (("frozen", "signed"), ("baseline", "snaphu"),
                                  *((f"adapted{s}", "signed") for s in SEEDS))]
    rng = np.random.default_rng(42)
    for x, (run, method) in enumerate(groups):
        tiles = defaultdict(list)
        for row in gulf:
            if (row["run"], row["method"]) == (run, method):
                tiles[row["tile"]].append(float(row["rmse"]))
        values = [np.mean(v) for v in tiles.values()]
        if not values:
            raise ValueError(f"Missing Gulf Coast arm {run}/{method}")
        color = (GRAY, BLUE, TEAL, TEAL, TEAL)[x]
        ax.scatter(x+rng.uniform(-.14, .14, len(values)), values, s=10, alpha=.55, color=color)
        ax.plot([x-.19, x+.19], [np.mean(values)]*2, color=INK, linewidth=1.5)
    ax.set(xticks=range(5), xticklabels=["Frozen", "SNAPHU", "42", "43", "44"],
           xlabel="Adapted seeds shown at right", ylabel="Tile-mean increment RMSE (rad)")

    ax = axes[0, 1]
    panel(ax, "b", "South Napa · same component")
    methods = (("frozen", "signed", "Frozen"), ("baseline", "snaphu", "SNAPHU"),
               ("adapted42", "signed", "Adapted"))
    for i, (run, method, label) in enumerate(methods):
        rows = [r for r in napa if (r["run"], r["method"]) == (run, method)
                and r["same_valid_component"].lower() == "true"]
        if len(rows) != 3:
            raise ValueError("Expected three same-component station pairs")
        names = [f"{r['station_a']}–{r['station_b']}" for r in rows]
        ax.plot(np.arange(len(rows)) + .10*(i-1), [100*float(r["residual_m"]) for r in rows],
                linestyle="none", marker=MARKERS[i], color=(GRAY, BLUE, TEAL)[i], label=label)
    ax.axhline(0, color="#9FABB5", linewidth=.8)
    ax.set(xticks=range(3), xticklabels=names, ylabel="SAR minus GNSS LOS (cm)")
    ax.tick_params(axis="x", labelrotation=13)
    ax.legend(frameon=False, fontsize=8, loc="best")

    with np.load(napa_root / "napa_maps.npz") as maps:
        lon, lat = maps["longitude"], maps["latitude"]
        extent = [lon.min(), lon.max(), lat.min(), lat.max()]
        valid = maps["valid"]
        coherence = np.ma.masked_less_equal(maps["coherence"], 0)
        # Keep the integer convention in the archive. Gray isolates valid
        # zero differences from white no-data pixels.
        cycles = np.ma.masked_where(~valid, maps["adapted42_signed_minus_neutral_cycles"])
        ax = axes[1, 0]
        panel(ax, "c", "South Napa · coherence")
        image = ax.imshow(coherence, extent=extent, origin="upper" if lat[0] > lat[-1] else "lower",
                          cmap="cividis", vmin=0, vmax=1, interpolation="nearest", aspect="equal")
        fig.colorbar(image, ax=ax, shrink=.75, ticks=[0, .5, 1])
        ax = axes[1, 1]
        panel(ax, "d", "Signed minus cost-averaged")
        colors = plt.get_cmap("RdBu_r", 7)(np.arange(7))
        colors[3] = (.87, .89, .91, 1)
        color = ListedColormap(colors)
        bounds = np.arange(-3.5, 4.5)
        image = ax.imshow(np.ma.clip(cycles, -3, 3), extent=extent,
                          origin="upper" if lat[0] > lat[-1] else "lower", cmap=color,
                          norm=BoundaryNorm(bounds, color.N), interpolation="nearest", aspect="equal")
        fig.colorbar(image, ax=ax, shrink=.75, ticks=[-3, 0, 3], label="Cycles")
    for ax in axes[1]:
        ax.set(xlabel="Longitude (°)", ylabel="Latitude (°)")
        ax.set_xticks([-122.4, -122.1, -121.8])
        ax.set_yticks([38.2, 38.4, 38.6])
        shown_stations = [r for r in stations if r["usable"].lower() == "true"]
        ax.scatter([float(r["longitude"]) for r in shown_stations],
                   [float(r["latitude"]) for r in shown_stations],
                   s=26, marker="^", color=INK, edgecolors="white", linewidths=.6)
    finish(fig, out, "fig_uavsar_transfer_checks")


def completed(root):
    manifest = read_json(root / "manifest.json")
    if not manifest["complete"]:
        raise ValueError(f"Refusing to plot an incomplete evaluation: {root}")
    return manifest


def factorial_figure(root, out):
    completed(root)
    report = read_json(root / "report.json")
    lookup = {(r["band"], r["regime"], r["density"], r["run"], r["method"]): r
              for r in report["cells"]}
    fig, axes = plt.subplots(1, 3, figsize=(7.35, 2.6), layout="constrained")
    ax = axes[0]
    panel(ax, "a", "Adaptation interaction")
    for i, (seed, marker) in enumerate(zip(SEEDS, MARKERS)):
        r = report["primary"][f"adapted{seed}"]
        mean, (lo, hi) = r["mean"], r["ci95"]
        ax.hlines(i, 100*lo, 100*hi, color=TEAL, linewidth=1.2)
        ax.plot(100*mean, i, color=TEAL, marker=marker, linestyle="none")
    ax.axvline(0, color=GRAY, linewidth=.8)
    ax.set(xlabel="Change in signed gain (pp)", yticks=range(3), yticklabels=SEEDS)
    shown = [r["mean_slip"] for r in lookup.values() if
             r["method"] == "snaphu" or r["method"] == "signed" or
             (r["run"].startswith("adapted") and r["method"] == "neutral_cost")]
    ymax = max(.01, np.ceil(max(shown) / .01) * .01)
    for ax, letter, regime in zip(axes[1:], "bc", ("higher", "lower")):
        panel(ax, letter, f"{regime.capitalize()} coherence")
        for names, method, color, label in (
            (["baseline"], "snaphu", BLUE, "Calibrated SNAPHU"),
            (["frozen"], "signed", GRAY, "Frozen signed"),
            ([f"adapted{s}" for s in SEEDS], "signed", TEAL, "Adapted signed"),
            ([f"adapted{s}" for s in SEEDS], "neutral_cost", OCHRE, "Adapted neutral"),
        ):
            values = [np.mean([lookup[b, regime, "dense", n, method]["mean_slip"] for n in names])
                      for b in ("C", "L")]
            ax.plot([0, 1], values, marker="o", color=color, label=label)
        ax.set(xlim=(-.14, 1.14), xticks=[0, 1], xticklabels=["C-band", "L-band"],
               ylabel="Mean slipped pixels", ylim=(0, ymax))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[-1].legend(frameon=False, fontsize=7, loc="best")
    finish(fig, out, "fig_wavelength_regime_factorial")


def sweep_figure(root, out, archive=None):
    manifest = completed(root)
    rows = read_csv(root / "per_tile.csv")
    grades, doses = manifest["grades_over_pi"], manifest["noise_power_fractions"]
    if archive:
        completed(archive)
        follow_up = read_json(archive / "report.json")
        fig = plt.figure(figsize=(7.35, 4.9))
        grid = fig.add_gridspec(2, 1, left=.105, right=.91, top=.90, bottom=.09,
                               height_ratios=(1.12, 1), hspace=.62)
        top = grid[0].subgridspec(1, 5, width_ratios=(1, 1, .055, 1, .055), wspace=.28)
        low = grid[1].subgridspec(1, 2, wspace=.27)
        axes = [fig.add_subplot(top[i]) for i in (0, 1, 3)]
        bars = {1: fig.add_subplot(top[2]), 2: fig.add_subplot(top[4])}
        bottom = [fig.add_subplot(low[i]) for i in range(2)]
    else:
        fig, axes = plt.subplots(1, 3, figsize=(7.35, 2.55), layout="constrained")
    differences = defaultdict(dict)
    coherence = defaultdict(list)
    rates = defaultdict(list)
    for row in rows:
        dose, grade = (float(row[k]) for k in ("dose", "grade"))
        if row["method"] == "signed":
            key = row["group"], row["pair"], row["tile"], dose, grade
            differences[key][row["run"]] = float(row["slip"])
            rates[dose, grade, row["run"]].append(float(row["slip"]))
            if row["run"] == "frozen":
                coherence[dose].append(float(row["median_coherence"]))
    gaps = defaultdict(list)
    for (_, _, _, dose, grade), arms in differences.items():
        for seed in SEEDS:
            gaps[dose, grade].append(100*(arms[f"adapted{seed}"]-arms["frozen"]))
    panel(axes[0], "a", "Frozen signed")
    panel(axes[1], "b", "Adapted signed")
    panel(axes[2], "c", "Paired slip gap")
    limit = max(1., max(abs(np.mean(v)) for v in gaps.values()))
    upper_slip = max(10., np.ceil(max(100*np.mean(v) for v in rates.values())/10)*10)
    for i, ax in enumerate(axes):
        ax.grid(False)
        if i == 2:
            matrix = [[np.mean(gaps[d, g]) for g in grades] for d in doses]
            im = ax.imshow(matrix, cmap="RdBu_r", norm=TwoSlopeNorm(0, -limit, limit), aspect="auto")
            if archive:
                fig.colorbar(im, cax=bars[i])
                bars[i].set_title("pp", fontsize=8)
            else:
                fig.colorbar(im, ax=ax, shrink=.72, label="pp")
        else:
            runs = ["frozen"] if i == 0 else [f"adapted{s}" for s in SEEDS]
            matrix = [[100*np.mean([np.mean(rates[d, g, r]) for r in runs]) for g in grades] for d in doses]
            im = ax.imshow(matrix, cmap="YlGnBu", vmin=0, vmax=upper_slip, aspect="auto")
            if i == 1:
                if archive:
                    fig.colorbar(im, cax=bars[i])
                    bars[i].set_title("%", fontsize=8)
                else:
                    fig.colorbar(im, ax=ax, shrink=.72, label="Slip (%)")
        ax.set(xticks=range(len(grades)), xticklabels=[f"{g:g}" for g in grades],
               xlabel=r"Injection gradient / $\pi$" if i == 1 or not archive else "",
               yticks=range(len(doses)),
               yticklabels=[f"{np.median(coherence[d]):.2f}" for d in doses] if i == 0 else [])
        ax.tick_params(axis="x", labelsize=8)
    axes[0].set_ylabel("Median achieved coherence")
    if archive:
        lookup = {(float(r["grade"]), r["group"], r["run"]): 100*r["mean_slip_gap"]
                  for r in follow_up}
        panels = {}
        for grade in (1., 1.5):
            gulf = []
            for seed in SEEDS:
                paired = [100*(arms[f"adapted{seed}"]-arms["frozen"])
                          for (_, _, _, dose, g), arms in differences.items() if dose == 0 and g == grade]
                gulf.append(np.mean(paired))
            panels[grade] = [gulf, *[[lookup[grade, group, f"adapted{s}"] for s in SEEDS]
                                    for group in ("B_445d", "C_246d")]]
        for ax, letter, grade in zip(bottom, "de", panels):
            panel(ax, letter, rf"Native coherence at {grade:g}$\pi$")
            ax.axhline(0, color=GRAY, linewidth=.8)
            for i, values in enumerate(panels[grade]):
                for offset, value, marker in zip((-.10, 0, .10), values, MARKERS):
                    ax.plot(i+offset, value, color=(BLUE, OCHRE, OCHRE)[i],
                            marker=marker, linestyle="none", markersize=4.8)
            ax.set(xticks=range(3), xticklabels=["Gulf Coast", "California B", "California C"],
                   ylabel="Adapted − frozen slip (pp)" if letter == "d" else "", ylim=(-20, 12))
    finish(fig, out, "fig_uavsar_graded_sweep")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observed", type=Path,
                        default=Path("results/observed_seeds42_43_44_20261127_095513"))
    parser.add_argument("--real", type=Path, default=Path("results/real/uavsar_jag_20261126_133748"))
    parser.add_argument("--cband", type=Path, default=Path("results/fair_benchmark"))
    parser.add_argument("--napa-corrected", type=Path)
    parser.add_argument("--diagnostics", type=Path)
    parser.add_argument("--out", type=Path, default=Path("manuscript/submission_jag/figs"))
    args = parser.parse_args()
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10,
                         "pdf.fonttype": 42, "savefig.facecolor": "white"})
    args.out.mkdir(parents=True, exist_ok=True)
    cband_figure(args.cband, args.out)
    lbdlpu_figure(args.observed, args.out)
    if args.napa_corrected:
        completed(args.napa_corrected)
    uavsar_figure(args.real, args.out, args.napa_corrected)
    if args.diagnostics:
        factorial_figure(args.diagnostics / "factorial", args.out)
        archive = args.diagnostics / "archive_check"
        sweep_figure(args.diagnostics / "gulf_sweep", args.out, archive if archive.is_dir() else None)


if __name__ == "__main__":
    main()
