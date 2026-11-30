"""Run the paired wavelength factorial or the UAVSAR graded injection sweep."""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import torch

from scripts.lbdlpu_experiment import phase_summary, sha256, write_json
from scripts.run_uavsar_real import (
    GULF_ACQUISITIONS, TILE, Solver, anchor_mask, annotation, binary, block_mean,
    checked_solutions, checkpoints, injection_residual, phase_input, write_rows,
)
from src import baselines, lbdlpu, mcf, metrics, utils
from src.synthetic_engine import (
    SyntheticConfig, SyntheticInterferogramGenerator, coherence_phase_std, power_law_field,
)


C_WAVELENGTH = 0.0555
UAVSAR_WAVELENGTH = 0.238403545
SOURCE_HASH = "c09dbc6c4669ad04b8135253f4dcd02bd91f8e13970d17cf23111348fa7316bc"
REGIMES = {"higher": ((.50, .96), 8), "lower": ((.25, .76), 4)}
# LOS displacement ranges in metres. Dense scenes have a localized steep edge,
# so they can contain ambiguous gradients without requiring large scene-wide motion.
DENSITY = {"smooth": (.06, .18), "mixed": (.14, .36), "dense": (.25, .75)}
GRADES = (0, .25, .5, .75, 1, 1.5)
DOSES = (0, .30, .65)
LOOKS = (8, 3)
CONTROLS = ("signed", "neutral_cost")


class DiagnosticSolver(Solver):
    """Reuse checkpoint loading and decode the two predeclared cost arms."""

    @torch.inference_mode()
    def __call__(self, psi, coherence):
        start = time.perf_counter()
        encoded = utils.encode_input(torch.from_numpy(psi), include_grad=self.include_grad)
        logits, _ = self.model.encode({"input": encoded[None].to(self.device)})
        probabilities = logits.reshape(2, 3, *psi.shape).double().softmax(dim=1).cpu().numpy()
        costs, _ = lbdlpu.marginal_costs(probabilities)
        inference = time.perf_counter() - start
        for method, directed in zip(CONTROLS, (costs, lbdlpu.average_directional_costs(costs))):
            start = time.perf_counter()
            estimate = lbdlpu.solve(psi, directed, cost_scale=1000)
            yield method, estimate, inference, time.perf_counter() - start


def edge_values(field, mask=None):
    dx, dy = (np.abs(np.diff(field, axis=axis)) for axis in (1, 0))
    if mask is None:
        return np.concatenate((dx.ravel(), dy.ravel()))
    return np.concatenate((dx[mask[:, :-1] & mask[:, 1:]], dy[mask[:-1] & mask[1:]]))


def field_statistics(field, mask):
    lo, hi = np.quantile(field[mask], (.01, .99))
    gradients = edge_values(field, mask)
    return dict(displacement_span_p99_p01_m=float(hi - lo),
                displacement_gradient95_m_per_pixel=float(np.quantile(gradients, .95)),
                displacement_gradient_max_m_per_pixel=float(gradients.max()))


def factorial_scenes(count, stream, l_wavelength, *, first=0):
    gen = SyntheticInterferogramGenerator(SyntheticConfig(pixel_spacing_m=20, wavelength_m=C_WAVELENGTH))
    valid = np.ones((TILE, TILE), dtype=bool)
    mechanisms = ("okada", "mogi", "subsidence")
    for index in range(first, count):
        rng = np.random.default_rng(np.random.SeedSequence([20261127, stream, index]))
        density = tuple(DENSITY)[index % len(DENSITY)]
        mechanism = mechanisms[(index // len(DENSITY)) % len(mechanisms)]
        los = gen._deformation_phase(rng, forced_kind=mechanism) * C_WAVELENGTH / (4 * np.pi)
        lo, centre, hi = np.quantile(los, (.01, .50, .99))
        los = (los-centre) * (rng.uniform(*DENSITY[density]) / (hi-lo))
        if density == "dense":
            angle = rng.uniform(0, 2*np.pi)
            origin_e, origin_n = rng.uniform(-.2, .2, 2) * TILE * gen.cfg.pixel_spacing_m
            x, y = gen.E-origin_e, gen.N-origin_n
            along = (np.cos(angle)*x + np.sin(angle)*y) / gen.cfg.pixel_spacing_m
            across = (-np.sin(angle)*x + np.cos(angle)*y) / gen.cfg.pixel_spacing_m
            # Finite fault-like step, taper along strike and back to the smooth
            # background across strike. Only the immediate edge is discontinuous.
            taper = np.maximum(0, 1-(along/rng.uniform(30, 68))**2-(across/26)**2)**2
            los += rng.choice([-1, 1]) * rng.uniform(.15, .32) * np.sign(across) * taper / 2
        texture = power_law_field(TILE, 3, rng)
        texture = (texture - texture.min()) / np.ptp(texture)
        noise = rng.standard_normal(los.shape)
        base = dict(scene=index, mechanism=mechanism, density=density, **field_statistics(los, valid))
        for regime, ((low, high), looks) in REGIMES.items():
            coherence = (low + (high - low) * texture).astype(np.float32)
            error = noise * coherence_phase_std(coherence, looks)
            for band, wavelength in (("C", C_WAVELENGTH), ("L", l_wavelength)):
                phi = 4 * np.pi / wavelength * los
                psi = mcf.wrap(phi + error).astype(np.float32)
                row = dict(base, regime=regime, band=band, wavelength_m=wavelength,
                           coherence_mean=float(coherence.mean()),
                           true_edges_above_pi=float(np.mean(edge_values(phi) > np.pi)))
                yield row, psi, phi, coherence, valid


def audit_lb_support(root, wavelength, expected_index, out, count=120):
    index = root / "index.jsonl"
    if expected_index and sha256(index) != expected_index:
        raise ValueError("LB-DLPU index differs from the adapted checkpoints")
    training = [row for line in index.read_text(encoding="utf-8").splitlines()
                if (row := json.loads(line))["split"] == "train"]
    factor = wavelength / (4 * np.pi)
    rows = []
    for row in training:
        deformation = row.get("components", {}).get("defo") or {}
        gradient = row.get("max_grad_rad_per_px")
        rows.append(dict(scene=row["id"], density=row["difficulty"], sensor=row["sensor"],
                         mechanism="+".join(deformation.get("sources", [])),
                         coherence_mean=row.get("mean_coherence"),
                         displacement_gradient_max_m_per_pixel=None if gradient is None else gradient * factor))
    write_rows(out / "lb_train_support.csv", rows)
    available = [r for r in training if (root / "sim" / "train" / f"{r['id']}.h5").is_file()]
    rng = np.random.default_rng(20261127)
    samples = []
    for row in rng.choice(available, size=min(count, len(available)), replace=False):
        with h5py.File(root / "sim" / "train" / f"{row['id']}.h5") as sample:
            if int(sample.attrs["seed"]) != row["seed"]:
                raise ValueError(f"Training patch does not match the pinned LB-DLPU index: {row['id']}")
            valid = ~np.asarray(sample["water_mask"], dtype=bool)
            samples.append(dict(scene=row["id"], **field_statistics(np.asarray(sample["phi"]) * factor, valid)))
    write_rows(out / "lb_train_patch_support.csv", samples)
    return dict(index_sha256=sha256(index), training_records=len(rows),
                available_training_patches=len(available), sampled_training_patches=len(samples))


def calibration_settings(candidates):
    settings = {}
    for row in sorted(candidates, key=lambda item: float(item["mean_rmse"])):
        settings.setdefault((row["band"], row["regime"]), (row["cost"], float(row["looks"])))
    if set(settings) != {(band, regime) for band in ("C", "L") for regime in REGIMES}:
        raise ValueError("SNAPHU calibration must cover all wavelength and regime cells")
    return settings


def calibrate_factorial(args):
    errors = defaultdict(list)
    for row, psi, phi, coherence, valid in factorial_scenes(args.calibration_fields, 0, args.l_wavelength_m):
        for cost in ("smooth", "defo"):
            for looks in (1, 4, 8):
                pred = baselines.snaphu_unwrap(psi, coherence, nlooks=looks, cost=cost)
                residual = metrics.aligned_residual(pred[valid], phi[valid])
                errors[row["band"], row["regime"], cost, looks].append(np.mean(residual**2)**.5)
    candidates = [dict(band=b, regime=r, cost=c, looks=l, mean_rmse=float(np.mean(values)))
                  for (b, r, c, l), values in errors.items()]
    write_rows(args.out / "snaphu_calibration.csv", candidates)
    return calibration_settings(candidates)


def simulation_score(pred, phi, psi, valid, wavelength):
    clean_residual = pred[valid].astype(np.float64) - phi[valid]
    aligned = clean_residual - clean_residual.mean()
    # Identify the observed-congruent branch nearest the clean reference.
    lift = phi[valid] + mcf.wrap(psi[valid].astype(np.float64) - phi[valid])
    cycles = np.rint((pred[valid].astype(np.float64) - lift) / mcf.TWO_PI).astype(int)
    integers, counts = np.unique(cycles, return_counts=True)
    rmse = float(np.sqrt(np.mean(aligned**2)))
    return dict(rmse_rad=rmse, rmse_m=rmse * wavelength / (4 * np.pi),
                slip=float(np.mean(cycles != integers[np.argmax(counts)])),
                slip_mean_aligned=float(np.mean(np.rint(aligned / mcf.TWO_PI) != 0)))


def mean_interval(values, rng, draws):
    values = np.asarray(values, dtype=float)
    ci = None
    if draws and len(values) >= 2:
        samples = values[rng.integers(len(values), size=(draws, len(values)))].mean(axis=1)
        ci = np.quantile(samples, [.025, .975]).tolist()
    return dict(n=len(values), mean=float(values.mean()), ci95=ci)


def factorial_summary(rows, draws):
    rng = np.random.default_rng(20261127)
    groups = defaultdict(list)
    for r in rows:
        for density in ("all", r["density"]):
            groups[r["band"], r["regime"], density, r["run"], r["method"]].append(r)
    summary = []
    for (band, regime, density, run, method), group in groups.items():
        rmse = [r["rmse_rad"] for r in group]
        slip = np.asarray([r["slip"] for r in group])
        summary.append(dict(band=band, regime=regime, density=density, run=run, method=method,
                            n=len(group), mean_rmse_rad=float(np.mean(rmse)),
                            mean_rmse_m=float(np.mean([r["rmse_m"] for r in group])),
                            cvar95_rmse_rad=float(phase_summary(rmse)[3]), mean_slip=float(slip.mean()),
                            scenes_slip_ge_005=float(np.mean(slip >= .05))))
    dense = defaultdict(dict)
    for r in rows:
        if r["density"] == "dense" and r["band"] == "L":
            dense[r["run"], r["method"]][r["scene"], r["regime"]] = r["slip"]
    primary = {}
    for run, method in sorted(dense):
        if not run.startswith("adapted") or method != "signed":
            continue
        gains = {}
        for name in (run, "frozen"):
            s, n = (dense[name, mode] for mode in CONTROLS)
            if s.keys() != n.keys():
                raise ValueError("Missing paired dense factorial arms")
            scenes = sorted({i for i, _ in s})
            gains[name] = np.asarray([np.mean([n[i, r] - s[i, r] for r in REGIMES]) for i in scenes])
        primary[run] = dict(adapted_gain=float(gains[run].mean()), frozen_gain=float(gains["frozen"].mean()),
                            **mean_interval(gains[run] - gains["frozen"], rng, draws))
    factorial_effects = []
    for run, method in sorted({(r["run"], r["method"]) for r in rows}):
        for density in ("all", *DENSITY):
            arms = { (b, g): {r["scene"]: r for r in groups[b, g, density, run, method]}
                     for b in ("C", "L") for g in REGIMES}
            ids = sorted(arms["C", "higher"])
            if not ids:
                continue
            for field in ("slip", "rmse_rad", "rmse_m"):
                ch, cl, lh, ll = (np.asarray([arms[b, g][i][field] for i in ids]) for b, g in arms)
                for label, effect in (("L-C_higher", lh-ch), ("L-C_lower", ll-cl),
                                      ("lower-higher_C", cl-ch), ("lower-higher_L", ll-lh),
                                      ("wavelength_by_regime", (ll-cl)-(lh-ch))):
                    factorial_effects.append(dict(run=run, method=method, density=density, metric=field,
                                                  contrast=label, **mean_interval(effect, rng, draws)))
    return dict(primary=primary, cells=summary, secondary=factorial_effects)


def run_factorial(args, manifest, solvers):
    if args.lb_data:
        index = manifest["checkpoints"].get("adapted42", {}).get("training", {}).get("index_sha256")
        manifest["lb_support_audit"] = audit_lb_support(args.lb_data, args.l_wavelength_m, index, args.out)
        write_json(args.out / "manifest.json", manifest)
    if solvers and args.reuse_calibration:
        candidates = read_csv(args.reuse_calibration)
        write_rows(args.out / "snaphu_calibration.csv", candidates)
        manifest["calibration_sha256"] = sha256(args.reuse_calibration)
        settings = calibration_settings(candidates)
    else:
        settings = calibrate_factorial(args) if solvers else {}
    design = []
    rows = []
    stop = args.stop if args.stop is not None else args.fields
    for row, psi, phi, coherence, valid in factorial_scenes(
        stop, 1, args.l_wavelength_m, first=args.start,
    ):
        design.append(row)
        if not solvers:
            continue
        args.snaphu_cost, args.snaphu_looks = settings[row["band"], row["regime"]]
        for run, solver in solvers.items():
            for method, pred, runtime in checked_solutions(solver, psi, coherence, valid, str(row["scene"])):
                rows.append(dict(row, run=run, method=method, **runtime,
                                 **simulation_score(pred, phi, psi, valid, row["wavelength_m"])))
        if len(design) % 40 == 0:
            print(f"Factorial: {len(design) // 4}/{stop-args.start} fields", flush=True)
            write_rows(args.out / "per_scene.csv", rows)
    write_rows(args.out / "design.csv", design)
    if rows:
        write_rows(args.out / "per_scene.csv", rows)
        if args.start == 0 and stop == args.fields:
            write_json(args.out / "report.json", factorial_summary(rows, args.bootstrap))


def carrier_pairs(args):
    if not args.pairs:
        root = args.data / "gulf_coast" / "uavsar"
        first, second = (root / f"gulfco_00702_{date}_L090HH_01_BU.ann" for date in GULF_ACQUISITIONS[1:])
        return [dict(pair="gulf_20121026_20130402", group="gulfco_00702", first=first, second=second)]
    rows = json.loads(args.pairs.read_text(encoding="utf-8"))
    groups_by_file = {}
    identifiers = set()
    acquired_pairs = set()
    for row in rows:
        if row["pair"] in identifiers:
            raise ValueError("Duplicate UAVSAR pair ID")
        identifiers.add(row["pair"])
        for arm in ("first", "second"):
            row[arm] = (args.pairs.parent / row[arm]).resolve()
            previous = groups_by_file.setdefault(row[arm], row["group"])
            if previous != row["group"]:
                raise ValueError("Pairs sharing an acquisition must have the same group")
        signature = frozenset((row["first"], row["second"]))
        if len(signature) != 2 or signature in acquired_pairs:
            raise ValueError("Each physical acquisition pair must appear once")
        acquired_pairs.add(signature)
    if not rows:
        raise ValueError("No UAVSAR pairs supplied")
    return rows


def open_carrier(pair):
    shape, views = None, []
    for arm in ("first", "second"):
        path = pair[arm]
        meta = annotation(path)
        grid = tuple(meta[f"slc_1_1x1_mag.{key}"] for key in
                     ("set_rows", "set_cols", "row_addr", "col_addr", "row_mult", "col_mult"))
        if shape and shape != grid:
            raise ValueError(f"UAVSAR grid mismatch on {pair['pair']}")
        shape = grid
        views.append(binary(path.parent / meta["slc_1_1x1"], tuple(map(int, grid[:2])), "<c8"))
    return views


def observation(first, second, power_first):
    cross = block_mean(first * second.conj(), LOOKS)
    denom = np.sqrt(power_first * block_mean(np.abs(second)**2, LOOKS))
    coherence = np.divide(np.abs(cross), denom, out=np.zeros_like(denom), where=denom > 0)
    return phase_input(cross, coherence)


def injection_template(rng, family):
    axis = np.linspace(-1, 1, TILE)
    y, x = np.meshgrid(axis, axis, indexing="ij")
    angle = rng.uniform(0, 2*np.pi)
    x, y = np.cos(angle)*x + np.sin(angle)*y, -np.sin(angle)*x + np.cos(angle)*y
    envelope = np.maximum(0, 1-(x/.64)**2-(y/.46)**2)**2
    template = envelope if family == "bump" else envelope * np.tanh(x/.075)
    support = envelope > 0
    scale = np.quantile(edge_values(template, support), .95)
    return template * rng.choice([-1, 1]) / scale, support


def sweep_summary(rows, bootstrap):
    means = defaultdict(list)
    pairs = defaultdict(dict)
    for row in rows:
        key = tuple(row[k] for k in ("group", "pair", "tile", "dose", "grade"))
        pairs[key][row["run"], row["method"]] = row
    for (group, pair, tile, dose, grade), arms in pairs.items():
        frozen = arms["frozen", "signed"]
        for (run, method), row in arms.items():
            if run.startswith("adapted") and method == "signed":
                neutral = arms[run, "neutral_cost"]
                means[group, pair, dose, grade, run].append(
                    (row["slip"] - frozen["slip"], row["rmse"] - frozen["rmse"],
                     neutral["slip"] - row["slip"], row["median_coherence"]))
    pair_rows, clusters = [], defaultdict(list)
    for (group, pair, dose, grade, run), values in means.items():
        avg = np.mean(values, axis=0)
        pair_rows.append(dict(group=group, pair=pair, dose=dose, grade=grade, run=run, tiles=len(values),
                              adapted_minus_frozen_slip=avg[0], adapted_minus_frozen_rmse=avg[1],
                              signed_slip_gain=avg[2], achieved_coherence=avg[3]))
        clusters[group, dose, grade, run].append(avg)
    cells = defaultdict(dict)
    for (group, dose, grade, run), values in clusters.items():
        cells[dose, grade, run][group] = np.mean(values, axis=0)
    rng = np.random.default_rng(20261127)
    summary = []
    for (dose, grade, run), group_values in sorted(cells.items()):
        current = {g: float(v[0]) for g, v in group_values.items()}
        # Only resample groups when the run includes enough independent acquisition groups.
        draws = bootstrap if len(current) >= 5 else 0
        native = cells[0, grade, run]
        summary.append(dict(dose=dose, grade=grade, run=run, by_group=current,
                            adapted_minus_frozen_slip=mean_interval(list(current.values()), rng, draws),
                            dose_change_in_gap=mean_interval(
                                [value - native[group][0] for group, value in current.items()], rng, draws),
                            leave_one_group_out={
                                g: float(np.mean([v for k, v in current.items() if k != g]))
                                for g in current if len(current) > 1}))
    return pair_rows, summary


def run_sweep(args, manifest, solvers):
    pairs = carrier_pairs(args)
    manifest["pairs"] = [{**p, **{k: str(p[k]) for k in ("first", "second")},
                          **{f"{k}_annotation_sha256": sha256(p[k]) for k in ("first", "second")}} for p in pairs]
    write_json(args.out / "manifest.json", manifest)
    rows, audit, design, native_disagreement = [], [], [], []
    for pair_number, pair in enumerate(pairs):
        views = open_carrier(pair)
        height, width = (TILE * look for look in LOOKS)
        margin_y, margin_x = height, width
        if views[0].shape[0] < 2*margin_y or views[0].shape[1] < 2*margin_x:
            raise ValueError(f"Carrier is too small for the fixed tile grid: {pair['pair']}")
        centres_y = np.linspace(margin_y, views[0].shape[0]-margin_y, 8, dtype=int)
        centres_x = np.linspace(margin_x, views[0].shape[1]-margin_x, 4, dtype=int)
        kept = 0
        for index, (y, x) in enumerate((int(y), int(x)) for y in centres_y for x in centres_x):
            if index < args.start or (args.stop is not None and index >= args.stop):
                continue
            size_y, size_x = height//2, width//2
            first, second = (v[y-size_y:y+size_y, x-size_x:x+size_x] for v in views)
            power_first = block_mean(np.abs(first)**2, LOOKS)
            native, coherence = observation(first, second, power_first)
            native_valid = coherence >= .30
            rng = np.random.default_rng(np.random.SeedSequence([20261127, pair_number, index]))
            template, support = injection_template(rng, args.family)
            anchor_valid = native_valid & ~support
            record = dict(pair=pair["pair"], group=pair["group"], tile=index, row=y, column=x,
                          native_valid_fraction=float(native_valid.mean()),
                          injection_valid_fraction=float(native_valid[support].mean()))
            accepted = native_valid.mean() >= .10 and native_valid[support].mean() >= .10 and anchor_valid.sum() >= 9
            audit.append(dict(record, accepted=bool(accepted)))
            if not accepted:
                continue
            valid = native_valid
            anchor = anchor_mask(coherence, anchor_valid) & ~support
            if not anchor.any() or not edge_values(native, valid).size:
                raise ValueError(f"No valid scoring edges or anchor for {pair['pair']} tile {index}")
            record["background_wrapped_gradient95"] = float(np.quantile(np.concatenate([
                np.abs(mcf.wrap(np.diff(native, axis=1)))[valid[:, 1:] & valid[:, :-1]],
                np.abs(mcf.wrap(np.diff(native, axis=0)))[valid[1:, :] & valid[:-1, :]],
            ]), .95))
            power_second = block_mean(np.abs(second)**2, LOOKS)
            noise_power = np.repeat(np.repeat(power_second, LOOKS[0], axis=0), LOOKS[1], axis=1)
            noise = ((rng.standard_normal(second.shape, dtype=np.float32)
                      + 1j*rng.standard_normal(second.shape, dtype=np.float32))
                     * np.sqrt(noise_power / 2))
            for dose in DOSES:
                degraded = second if dose == 0 else np.sqrt(1-dose)*second + np.sqrt(dose)*noise
                psi, gamma = observation(first, degraded, power_first)
                original = {}
                if solvers:
                    args.snaphu_looks = 1
                    args.snaphu_cost = "smooth"
                    for run, solver in solvers.items():
                        for method, result, _ in checked_solutions(solver, psi, gamma, valid, pair["pair"]):
                            original[run, method] = result
                    if dose == 0:
                        frozen = original["frozen", "signed"]
                        for (run, method), estimate in original.items():
                            if run.startswith("adapted") and method == "signed":
                                score, _ = injection_residual(estimate, frozen, np.zeros_like(psi), anchor, valid)
                                native_disagreement.append(dict(record, run=run, **score))
                for grade in GRADES:
                    signal = template * np.pi * grade
                    edges = edge_values(signal, support)
                    cell = dict(record, dose=dose, grade=grade, family=args.family,
                                median_coherence=float(np.median(gamma[valid])),
                                injection_gradient95=float(np.quantile(edges, .95)),
                                injection_edges_above_pi=float(np.mean(edges > np.pi)))
                    design.append(cell)
                    # The multiplier is constant within each look, so rotating the
                    # multilooked cross product is exactly the native-SLC injection.
                    injected = psi if grade == 0 else mcf.wrap(psi.astype(np.float64) + signal).astype(np.float32)
                    if not solvers:
                        if grade and not np.allclose(mcf.wrap(injected-psi-signal), 0, atol=1e-5):
                            raise ValueError("Differential phase injection invariant failed")
                        continue
                    for run, solver in solvers.items():
                        for method, pred, runtime in checked_solutions(solver, injected, gamma, valid, pair["pair"]):
                            score, _ = injection_residual(pred, original[run, method], signal, anchor, valid)
                            if grade == 0 and (score["slip"] or score["rmse"] > .01):
                                raise ValueError(f"Zero-injection invariance failed for {run}/{method}")
                            rows.append(dict(cell, run=run, method=method, **score, **runtime))
            kept += 1
            print(f"Sweep: {pair['pair']} tile {index}", flush=True)
            if args.limit_tiles and kept >= args.limit_tiles:
                break
        if kept == 0:
            raise ValueError(f"No valid tiles in {pair['pair']}")
        write_rows(args.out / "per_tile.csv", rows)
    write_rows(args.out / "tile_audit.csv", audit)
    write_rows(args.out / "design.csv", design)
    write_rows(args.out / "native_disagreement.csv", native_disagreement)
    if rows:
        per_pair, summary = sweep_summary(rows, args.bootstrap)
        write_rows(args.out / "pair_effects.csv", per_pair)
        write_json(args.out / "report.json", summary)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def merge_shards(args):
    """Combine disjoint, complete shards and optionally a completed CSV prefix."""
    if args.experiment != "factorial" and args.prefix:
        raise ValueError("A partial prefix is supported for the factorial only")
    args.out.mkdir(parents=True, exist_ok=False)
    manifests = [json.loads((p / "manifest.json").read_text()) for p in args.parts]
    if any(not m["complete"] or m["preflight"] or m["experiment"] != args.experiment
           for m in manifests):
        raise ValueError("All submitted shards must be completed scored runs")
    ref = manifests[0]
    fields = (("fields", "calibration_fields", "wavelengths_m", "regimes", "base_los_p99_p01_span_m",
               "checkpoints", "primary", "alignment", "calibration_sha256")
              if args.experiment == "factorial" else
              ("looks", "grades_over_pi", "noise_power_fractions", "family", "checkpoints", "pairs"))
    if any(m[k] != ref[k] for m in manifests for k in fields):
        raise ValueError("Shard manifests describe different experiments")
    manifest = dict(ref, complete=False, range=None, merged_parts=[str(p) for p in args.parts])
    write_json(args.out / "manifest.json", manifest)
    if args.experiment == "factorial":
        rows = [r for p in args.parts for r in read_csv(p / "per_scene.csv")]
        if args.prefix:
            prefix = json.loads((args.prefix.parent / "manifest.json").read_text())
            for key in fields:
                if key != "calibration_sha256" and prefix[key] != ref[key]:
                    raise ValueError(f"The partial prefix disagrees with the shards on {key}")
            if sha256(args.prefix.parent / "snaphu_calibration.csv") != ref["calibration_sha256"]:
                raise ValueError("The partial prefix used a different calibration")
            rows += read_csv(args.prefix)
            manifest["prefix_sha256"] = sha256(args.prefix)
        base = {(b, r, run, method) for b in ("C", "L") for r in REGIMES
                for run in ("baseline", *ref["checkpoints"])
                for method in (("unit_mcf", "snaphu") if run == "baseline" else CONTROLS)}
        seen = defaultdict(set)
        for row in rows:
            row["scene"] = int(row["scene"])
            for key in ("slip", "rmse_rad", "rmse_m"):
                row[key] = float(row[key])
            arm = tuple(row[k] for k in ("band", "regime", "run", "method"))
            if arm in seen[row["scene"]]:
                raise ValueError(f"Duplicate factorial arm for scene {row['scene']}: {arm}")
            seen[row["scene"]].add(arm)
        if set(seen) != set(range(ref["fields"])) or any(a != base for a in seen.values()):
            raise ValueError("Incomplete or inconsistent factorial coverage")
        rows.sort(key=lambda r: (r["scene"], r["band"], r["regime"], r["run"], r["method"]))
        write_rows(args.out / "per_scene.csv", rows)
        design_fields = set(next(factorial_scenes(1, 1, args.l_wavelength_m))[0])
        write_rows(args.out / "design.csv", [{k: v for k, v in r.items() if k in design_fields}
                                             for r in rows if r["run"] == "frozen" and r["method"] == "signed"])
        write_rows(args.out / "snaphu_calibration.csv", read_csv(args.parts[0] / "snaphu_calibration.csv"))
        write_json(args.out / "report.json", factorial_summary(rows, args.bootstrap))
    else:
        rows = [r for p in args.parts for r in read_csv(p / "per_tile.csv")]
        audit = [r for p in args.parts for r in read_csv(p / "tile_audit.csv")]
        audit_keys = {(r["pair"], r["tile"]) for r in audit}
        expected = {(p["pair"], str(t)) for p in ref["pairs"] for t in range(32)}
        if len(audit_keys) != len(audit) or audit_keys != expected:
            raise ValueError("Incomplete or duplicate sweep tile coverage")
        seen = defaultdict(set)
        for row in rows:
            for key in ("dose", "grade", "slip", "rmse", "median_coherence"):
                row[key] = float(row[key])
            key = row["pair"], row["tile"]
            arm = tuple(row[k] for k in ("dose", "grade", "run", "method"))
            if arm in seen[key]:
                raise ValueError(f"Duplicate sweep arm for tile {key}: {arm}")
            seen[key].add(arm)
        accepted = {(r["pair"], r["tile"]) for r in audit if r["accepted"] == "True"}
        base = {(d, g, run, method) for d in DOSES for g in GRADES
                for run in ("baseline", *ref["checkpoints"])
                for method in (("unit_mcf", "snaphu") if run == "baseline" else CONTROLS)}
        if set(seen) != accepted or any(a != base for a in seen.values()):
            raise ValueError("Incomplete or inconsistent sweep arm coverage")
        rows.sort(key=lambda r: (r["pair"], int(r["tile"]), r["dose"], r["grade"], r["run"], r["method"]))
        write_rows(args.out / "per_tile.csv", rows)
        for filename in ("tile_audit.csv", "design.csv", "native_disagreement.csv"):
            write_rows(args.out / filename, [r for p in args.parts for r in read_csv(p / filename)])
        pair_rows, report = sweep_summary(rows, args.bootstrap)
        write_rows(args.out / "pair_effects.csv", pair_rows)
        write_json(args.out / "report.json", report)
    manifest["complete"] = True
    write_json(args.out / "manifest.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("factorial", "sweep"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--adapted", nargs="+", type=Path, default=[])
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--preflight", action="store_true", help="Prepare and audit inputs without model inference")
    parser.add_argument("--fields", type=int, default=1000)
    parser.add_argument("--calibration-fields", type=int, default=12)
    parser.add_argument("--lb-data", type=Path, help="Pinned LB-DLPU release root, for the training support audit")
    parser.add_argument("--l-wavelength-m", type=float, default=UAVSAR_WAVELENGTH)
    parser.add_argument("--wavelength-source", default="Gulf Coast UAVSAR annotation, nominal L-band sensitivity")
    parser.add_argument("--data", type=Path, default=Path("data/real"))
    parser.add_argument("--pairs", type=Path, help="JSON list with pair, acquisition group, first and second .ann paths")
    parser.add_argument("--limit-tiles", type=int, help="Limit accepted tiles per UAVSAR pair")
    parser.add_argument("--family", choices=("bump", "fault"), default="bump")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--start", type=int, default=0, help="First factorial field or planned UAVSAR tile")
    parser.add_argument("--stop", type=int, help="Exclusive end of factorial fields or planned UAVSAR tiles")
    parser.add_argument("--reuse-calibration", type=Path)
    parser.add_argument("--parts", nargs="+", type=Path, help="Merge completed shards instead of evaluating")
    parser.add_argument("--prefix", type=Path, help="Archived scored factorial CSV prefix")
    args = parser.parse_args()
    args.batch_size = 1
    args.skip_snaphu = False
    if (args.fields < 3 or args.calibration_fields < 3 or not np.isfinite(args.l_wavelength_m)
            or args.l_wavelength_m <= C_WAVELENGTH or args.bootstrap < 0
            or (args.limit_tiles is not None and args.limit_tiles < 1)):
        parser.error("Invalid field count, calibration count, wavelength, tile limit or bootstrap count")
    if args.parts:
        merge_shards(args)
        return
    end = args.fields if args.experiment == "factorial" else 32
    if not 0 <= args.start < (args.stop if args.stop is not None else end) <= end:
        parser.error("Invalid range of fields or tiles")
    manifest = dict(experiment=args.experiment, complete=False, preflight=args.preflight,
                    range=[args.start, args.stop if args.stop is not None else end])
    if args.experiment == "factorial":
        manifest.update(fields=args.fields, calibration_fields=args.calibration_fields, pixel_spacing_m=20,
                        wavelengths_m=dict(C=C_WAVELENGTH, L=args.l_wavelength_m),
                        l_wavelength_source=args.wavelength_source, regimes=REGIMES,
                        base_los_p99_p01_span_m=DENSITY, dense_localized_step_m=[.15, .32],
                        seed_family=20261127, lb_support="clean phase expressed in LOS-equivalent metres",
                        primary="Dense L-band mean slipped-pixel fraction, equal-weight regime interaction "
                                "(adapted neutral - adapted signed) - (frozen neutral - frozen signed)",
                        alignment="Nearest clean observed-congruent lift, global modal integer alignment")
    else:
        manifest.update(looks=LOOKS, grades_over_pi=GRADES, noise_power_fractions=DOSES, family=args.family,
                        tile_limit=args.limit_tiles, primary="Adapted signed minus frozen signed differential slip",
                        scope="Known increment on unknown real phase; one group is a development pilot")
    solvers = {}
    if not args.preflight:
        if not args.source or sha256(args.source) != SOURCE_HASH:
            parser.error("Use the complete, verified original edge_dlpu_clean.pt")
        args.diagnostic = False
        info = checkpoints(args)
        if any(item["training"].get("edge_target") != "observed-congruent"
               for name, item in info.items() if name != "frozen"):
            parser.error("Use corrected observation-congruent checkpoints for seeds 42–44")
        if not baselines.snaphu_available():
            parser.error("SNAPHU is required for the scored run")
        manifest.update(checkpoints=info, device=args.device, bootstrap=args.bootstrap,
                        cost_scale=1000, controls=CONTROLS)
        solvers = {"baseline": Solver(None, args)}
        solvers.update({name: DiagnosticSolver(item["path"], args) for name, item in info.items()})
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "manifest.json", manifest)
    (run_factorial if args.experiment == "factorial" else run_sweep)(args, manifest, solvers)
    manifest["complete"] = True
    write_json(args.out / "manifest.json", manifest)


if __name__ == "__main__":
    main()
