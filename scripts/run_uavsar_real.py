"""Evaluate fixed three-class checkpoints on the Gulf Coast and South Napa."""

from __future__ import annotations

import argparse
import csv
import itertools
import re
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

from scripts.lbdlpu_experiment import load_checkpoint, model_from_checkpoint, sha256, write_json
from scripts.unwrap_geotiff import edge_logits_over_roi
from src import baselines, lbdlpu, mcf, metrics


GULF_ACQUISITIONS = ("12053_004_120702", "12115_000_121026", "13052_008_130402")
GULF_PAIRS = ((0, 1), (1, 2), (0, 2))
# Highest pooled coherence on the primary 8x3 input grid. Keep it fixed for
# the 16x6 sensitivity run so the injection adds signal to the same acquisition pair.
GULF_INJECTION_PAIR = 1
NAPA_PAIR = "SanAnd_23511_14068-001_14128-002_0092d_s01_L090HH_02"
NAPA_STACK = "SanAnd_23511_14068_001_140529_L090HH_01_BC"
NAPA_STATIONS = ("DIXN", "P264", "P265", "PLSB", "UCD1", "VCVL")
NAPA_BOUNDS = (38.16, 38.71, -122.43, -121.72)
TILE = 256
CONTROLS = ("signed", "neutral_cost", "neutral_probability")
CLOSURE_PHASE_LIMIT = np.pi / 4


def annotation(path):
    fields = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        item = re.match(r"^\s*([^;=]+?)\s*\([^)]*\)\s*=\s*([^;]*)", line)
        if item:
            fields[item[1].strip()] = item[2].strip()
    return fields


def binary(path, shape, dtype):
    expected = int(np.prod(shape)) * np.dtype(dtype).itemsize
    if path.stat().st_size != expected:
        raise ValueError(f"Wrong size for {path}, expected {expected} bytes")
    return np.memmap(path, mode="r", dtype=dtype, shape=shape)


def write_rows(path, rows):
    if rows:
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader()
            writer.writerows(rows)


def block_mean(values, looks):
    ly, lx = looks
    height, width = values.shape
    return values.reshape(height // ly, ly, width // lx, lx).mean(axis=(1, 3))


def phase_input(igram, coherence):
    valid = np.isfinite(igram) & (np.abs(igram) > 0) & np.isfinite(coherence)
    return (np.angle(np.where(valid, igram, 0)).astype(np.float32),
            np.clip(np.where(valid, coherence, 0), 0, 1).astype(np.float32))


def gulf_inputs(root, looks, limit):
    slcs, grid = [], None
    for acq in GULF_ACQUISITIONS:
        stem = f"gulfco_00702_{acq}_L090HH_01_BU"
        meta = annotation(root / f"{stem}.ann")
        signature = tuple(meta[f"slc_1_1x1_mag.{key}"] for key in
                          ("set_rows", "set_cols", "row_addr", "col_addr", "row_mult", "col_mult"))
        if grid is not None and grid != signature:
            raise ValueError(f"Mismatched Gulf Coast stack grid: {stem}")
        grid = signature
        slcs.append(binary(root / meta["slc_1_1x1"], tuple(map(int, grid[:2])), "<c8"))
    height, width = (TILE * look for look in looks)
    # Use the same native tile centres for the two look settings.
    margin_y, margin_x = 16 * TILE // 2, 6 * TILE // 2
    rows = np.linspace(margin_y, slcs[0].shape[0] - margin_y, 8, dtype=int)
    cols = np.linspace(margin_x, slcs[0].shape[1] - margin_x, 4, dtype=int)
    candidates, tiles = [], []
    for tile_id, (y, x) in enumerate(itertools.product(rows, cols)):
        if limit is not None and tile_id >= limit:
            break
        y, x = int(y), int(x)
        region = np.s_[y-height//2:y+height//2, x-width//2:x+width//2]
        views = [slc[region] for slc in slcs]
        power = [block_mean(np.abs(view)**2, looks) for view in views]
        igram, phase, coh = [], [], []
        for first, second in GULF_PAIRS:
            z = block_mean(views[first] * views[second].conj(), looks)
            denom = np.sqrt(power[first] * power[second])
            c = np.divide(np.abs(z), denom, out=np.zeros_like(denom), where=denom > 0)
            p, c = phase_input(z, c)
            igram.append(z)
            phase.append(p)
            coh.append(c)
        phase, coh = np.stack(phase), np.stack(coh)
        valid = coh.min(axis=0) >= 0.30
        if valid.any():
            grad = np.concatenate((np.abs(mcf.wrap(np.diff(phase, axis=2)))[:, valid[:, :-1] & valid[:, 1:]],
                                   np.abs(mcf.wrap(np.diff(phase, axis=1)))[:, valid[:-1] & valid[1:]]), axis=1)
            fringe = float(grad.mean()) if grad.size else None
        else:
            fringe = None
        accepted = bool(valid.mean() >= 0.10 and fringe is not None)
        record = dict(tile=tile_id, centre_row=y, centre_col=x, retained=float(valid.mean()),
                      mean_abs_wrapped_grad_rad_px=fringe, accepted=accepted)
        candidates.append(record)
        if accepted:
            tiles.append(dict(record, psi=phase, coherence=coh, valid=valid, igram=igram))
    if not tiles:
        raise ValueError("No Gulf Coast windows met the fixed coverage criterion")
    low, high = np.quantile([tile["mean_abs_wrapped_grad_rad_px"] for tile in tiles], (1/3, 2/3))
    for tile in tiles:
        gradient = tile["mean_abs_wrapped_grad_rad_px"]
        tile["wrapped_gradient_stratum"] = "high" if gradient > high else "low" if gradient < low else "middle"
    return tiles, candidates, GULF_INJECTION_PAIR, [float(low), float(high)]


def injected_phase(tile_index, kind):
    """Fixed synthetic fields in rad on the output grid, independent of results."""
    rng = np.random.default_rng(2401 + tile_index)
    y, x = np.meshgrid(np.linspace(-1, 1, TILE), np.linspace(-1, 1, TILE), indexing="ij")
    azimuth = rng.uniform(0, 2*np.pi)
    ramp = 14 * (np.cos(azimuth)*x + np.sin(azimuth)*y)
    x0, y0 = rng.uniform(-0.35, 0.35, 2)
    width = rng.uniform(0.08, 0.15)
    bump = 950 * width * np.exp(-0.5*((x-x0)**2 + (y-y0)**2)/width**2)
    return {"smooth": ramp, "dense": bump, "mixed": 0.7*bump + ramp}[kind]


def anchor_mask(coherence, valid):
    # Choose one compact, well-covered reference using input data only.
    coverage = ndimage.uniform_filter(valid.astype(np.float32), size=9)
    quality = ndimage.uniform_filter(np.where(valid, coherence, 0), size=9)
    y, x = np.unravel_index(np.argmax(np.where(valid, coverage*quality, -1)), valid.shape)
    mask = np.zeros_like(valid)
    mask[max(0, y-4):y+5, max(0, x-4):x+5] = True
    return mask & valid


def closure_stats(unwrapped, psi, valid):
    wrapped = mcf.wrap(psi[0].astype(np.float64) + psi[1] - psi[2])
    closure = unwrapped[0] + unwrapped[1] - unwrapped[2]
    cycles = np.rint((closure - wrapped) / mcf.TWO_PI).astype(np.int32)
    x = valid[:, 1:] & valid[:, :-1]
    y = valid[1:] & valid[:-1]
    jumps_x, jumps_y = np.diff(cycles, axis=1) != 0, np.diff(cycles, axis=0) != 0
    jumps = np.count_nonzero(jumps_x & x) + np.count_nonzero(jumps_y & y)
    if not x.any() and not y.any():
        raise ValueError("Closure evaluation has no valid edges")
    labels, count = ndimage.label(valid)
    indices = np.flatnonzero(valid)
    group = labels.ravel()[indices]
    value = cycles.ravel()[indices]
    pairs, multiplicity = np.unique(np.column_stack((group, value)), axis=0, return_counts=True)
    modes = np.zeros(count + 1, dtype=int)
    np.maximum.at(modes, pairs[:, 0], multiplicity)
    # Screen the original multilooked triplet, independently of the solver.
    # Observational closure near the wrap cut can register as a cycle jump.
    core = valid & (np.abs(wrapped) <= CLOSURE_PHASE_LIMIT)
    core_x, core_y = core[:, 1:] & core[:, :-1], core[1:] & core[:-1]
    core_edges = int(core_x.sum() + core_y.sum())
    core_jumps = np.count_nonzero(jumps_x & core_x) + np.count_nonzero(jumps_y & core_y)
    return dict(jump_density=float(jumps / (x.sum() + y.sum())),
                low_closure_jump_density=float(core_jumps / core_edges) if core_edges else None,
                low_closure_edge_fraction=float(core_edges / (x.sum() + y.sum())),
                off_mode=float(1-modes.sum()/len(indices)),
                wrapped_closure_rmse=float(np.sqrt(np.mean(wrapped[valid]**2)))), cycles


def injection_residual(estimate, original, signal, anchor, valid):
    """Score change recovery with an integer gauge or with gauge-free edges."""
    error = estimate - original - signal
    cycles = np.rint(error / mcf.TWO_PI).astype(np.int32)
    offsets, counts = np.unique(cycles[anchor], return_counts=True)
    dominant = int(np.argmax(counts))
    error -= offsets[dominant] * mcf.TWO_PI
    cycles -= offsets[dominant]
    residual = error[valid]
    x, y = valid[:, 1:] & valid[:, :-1], valid[1:] & valid[:-1]
    cycle_edges = np.count_nonzero(np.diff(cycles, axis=1)[x]) + np.count_nonzero(np.diff(cycles, axis=0)[y])
    return dict(rmse=float(np.sqrt(np.mean(residual**2))),
                slip=float(np.mean(cycles[valid] != 0)),
                slip_free_rmse=float(np.sqrt(np.mean((residual-mcf.TWO_PI*cycles[valid])**2))),
                edge_cycle_error_fraction=float(cycle_edges / (x.sum() + y.sum())),
                anchor_agreement=float(counts[dominant] / counts.sum())), error


def gnss_observations(path, dates):
    with path.open(encoding="utf-8-sig") as stream:
        fields = stream.readline().split()
        wanted = {date.strftime("%y%b%d").upper() for date in dates}
        records = {}
        for line in stream:
            row = line.split()
            if len(row) == len(fields) and row[0] == path.stem and row[1] in wanted:
                if row[1] in records:
                    raise ValueError(f"Duplicate daily solution in {path}")
                records[row[1]] = dict(zip(fields, row))
    keys = [date.strftime("%y%b%d").upper() for date in dates]
    missing = [key for key in keys if key not in records]
    if not records:
        raise ValueError(f"No acquisition-day coordinates in {path}")
    if missing:
        position = next(iter(records.values()))
        return float(position["_latitude(deg)"]), float(position["_longitude(deg)"]), None, missing
    before, after = (records[key] for key in keys)
    enu = [sum(float(after[field])-float(before[field]) for field in axis) for axis in
           (("_e0(m)", "__east(m)"), ("____n0(m)", "_north(m)"), ("u0(m)", "____up(m)"))]
    return float(before["_latitude(deg)"]), float(before["_longitude(deg)"]), enu, []


def napa_geometry(root, stations):
    meta = annotation(root / f"{NAPA_STACK}.ann")
    if not all(any(re.match(r"stackline\d+$", key) and acq in value for key, value in meta.items())
               for acq in ("14068_001_140529", "14128_002_140829")):
        raise ValueError("The SLC stack does not contain both Napa pair acquisitions")
    nearest = {name: (np.inf, None) for name in stations}
    for segment in range(1, int(meta["Number of Segments"])+1):
        llh_id, lkv_id = f"llh_{segment}_2x8", f"lkv_{segment}_2x8"
        shape = tuple(int(meta[f"{llh_id} {axis}"]) for axis in ("Rows", "Columns")) + (3,)
        grid = binary(root / meta[llh_id], shape, "<f4")
        vectors = binary(root / meta[lkv_id], shape, "<f4")
        # This grid is smooth. Search a coarse grid, then the native neighbourhood.
        coarse = np.asarray(grid[::96, ::96, :2], dtype=np.float64)
        for name, (lat, lon, _, _) in stations.items():
            scale = np.cos(np.deg2rad(lat))
            distance = np.hypot(coarse[..., 0]-lat, (coarse[..., 1]-lon)*scale)
            y, x = np.unravel_index(np.nanargmin(distance), distance.shape)
            y, x = 96*y, 96*x
            y0, x0 = max(0, y-192), max(0, x-192)
            window = np.asarray(grid[y0:y+193, x0:x+193, :2], dtype=np.float64)
            distance = 111195*np.hypot(window[..., 0]-lat, (window[..., 1]-lon)*scale)
            i, j = np.unravel_index(np.nanargmin(distance), distance.shape)
            if distance[i, j] < nearest[name][0]:
                row, col = y0+i, x0+j
                vector = np.asarray(vectors[row, col], dtype=np.float64)
                norm = np.linalg.norm(vector)
                if not (10_000 <= norm <= 40_000 and vector[2] < 0):
                    raise ValueError(f"Invalid airborne look vector near {name}")
                nearest[name] = (float(distance[i, j]), (segment, int(row), int(col), vector/norm))
    return nearest


def napa_inputs(root, look):
    sar = root / "uavsar"
    meta = annotation(sar / f"{NAPA_PAIR}.ann")
    dates = [datetime.strptime(meta[f"Start Time of Acquisition for Pass {i}"], "%d-%b-%Y %H:%M:%S UTC")
             for i in (1, 2)]
    shape = tuple(int(meta[f"Ground Range Data {key}"]) for key in ("Latitude Lines", "Longitude Samples"))
    lat0, lon0, dy, dx = [float(meta[f"Ground Range Data {key}"]) for key in
                          ("Starting Latitude", "Starting Longitude", "Latitude Spacing", "Longitude Spacing")]
    igram = binary(sar / f"{NAPA_PAIR}.int.grd", shape, "<c8")
    corr = binary(sar / f"{NAPA_PAIR}.cor.grd", shape, "<f4")
    south, north, west, east = NAPA_BOUNDS
    row0, col0 = round((north-lat0)/dy), round((west-lon0)/dx)
    height, width = (round((south-lat0)/dy)-row0)//look, (round((east-lon0)/dx)-col0)//look
    psi, coh = np.zeros((2, height, width), dtype=np.float32)
    for lo in range(0, height, 16):
        hi = min(lo+16, height)
        region = np.s_[row0+lo*look:row0+hi*look, col0:col0+width*look]
        z, c = igram[region], corr[region]
        observed = np.isfinite(z) & (np.abs(z) > 0) & np.isfinite(c) & (c > 0)
        covering = block_mean(observed, (look, look)) >= 0.75
        # Coherent average of the complex interferogram, with an amplitude-weighted
        # coherence adjustment for phase cancellation inside the further look.
        z = np.where(observed, z, 0)
        pooled = block_mean(z, (look, look))
        power_proxy = np.divide(np.abs(z), c, out=np.zeros_like(c), where=observed)
        denom = block_mean(power_proxy, (look, look))
        effective = np.divide(np.abs(pooled), denom, out=np.zeros_like(denom), where=denom > 0)
        psi[lo:hi], coh[lo:hi] = phase_input(np.where(covering, pooled, 0), effective)
    valid = coh >= 0.25
    stations = {name: gnss_observations(root / "gnss" / f"{name}.tenv3", dates) for name in NAPA_STATIONS}
    geometry = napa_geometry(sar, stations)
    origin_lat, origin_lon = (lat0+dy*(row0+(look-1)/2), lon0+dx*(col0+(look-1)/2))
    lat = origin_lat + dy*look*np.arange(height)
    lon = origin_lon + dx*look*np.arange(width)
    stable = valid & (lat[:, None] >= 38.57) & (lon[None, :] >= -121.88) & (coh >= 0.5)
    audit = []
    for name, (y, x, enu, missing_dates) in stations.items():
        row, col = round((y-origin_lat)/(dy*look)), round((x-origin_lon)/(dx*look))
        if not (1 <= row < height-1 and 1 <= col < width-1):
            raise ValueError(f"Napa crop does not cover {name}")
        stable &= ((lat[:, None]-y)*111195)**2 + ((lon[None, :]-x)*87000)**2 > 1500**2
        distance, (segment, ly, lx, vector) = geometry[name]
        reason = None
        if missing_dates:
            reason = f"Missing acquisition-day GNSS: {', '.join(missing_dates)}"
        elif distance > 15:
            reason = "Outside stack geometry"
        elif not valid[row, col]:
            reason = "Below coherence or footprint threshold on evaluation grid"
        audit.append(dict(station=name, latitude=y, longitude=x, row=row, col=col,
                          segment=segment, lkv_row=ly, lkv_col=lx, lkv_distance_m=distance,
                          coherence=float(coh[row, col]), usable=reason is None, exclusion=reason,
                          **dict(zip(("gnss_east_m", "gnss_north_m", "gnss_up_m"), enu or (None,)*3)),
                          lkv_east=vector[0], lkv_north=vector[1], lkv_up=vector[2],
                          gnss_los_away_m=float(vector @ enu) if enu is not None else None))
    if not stable.any() or sum(station["usable"] for station in audit) < 2:
        raise ValueError("Napa needs a common stable reference and at least two usable stations")
    return dict(psi=psi, coherence=coh, valid=valid, anchor=anchor_mask(coh, stable),
                station_audit=audit, dates=[date.isoformat()+"Z" for date in dates],
                wavelength=float(meta["Center Wavelength"])/100, latitude=lat, longitude=lon)


class Solver:
    def __init__(self, checkpoint, args):
        self.args = args
        self.device = torch.device(args.device)
        self.model = None
        if checkpoint is not None:
            saved = load_checkpoint(checkpoint)
            self.model, _, self.include_grad = model_from_checkpoint(saved, self.device)
            self.model.eval()

    def __call__(self, psi, coherence):
        started = time.perf_counter()
        if self.model is None:
            yield "unit_mcf", mcf.unwrap_mcf(psi, backend="ortools"), 0.0, time.perf_counter()-started
            if not self.args.skip_snaphu:
                started = time.perf_counter()
                estimate = baselines.snaphu_unwrap(psi, coherence, nlooks=self.args.snaphu_looks,
                                                   cost=self.args.snaphu_cost)
                yield "snaphu", estimate, 0.0, time.perf_counter()-started
            return
        logits = edge_logits_over_roi(self.model, psi, self.device, TILE, 128,
                                     self.include_grad, self.args.batch_size)
        prob = mcf._softmax(logits.reshape(2, 3, *psi.shape), axis=1)
        first, _ = lbdlpu.marginal_costs(prob)
        inference = time.perf_counter()-started
        for control in CONTROLS:
            started = time.perf_counter()
            costs = first
            if control == "neutral_cost":
                costs = lbdlpu.average_directional_costs(first)
            elif control == "neutral_probability":
                costs, _ = lbdlpu.marginal_costs(lbdlpu.sign_neutral(prob))
            estimate = lbdlpu.solve(psi, costs, cost_scale=1000)
            yield control, estimate, inference, time.perf_counter()-started


def checked_solutions(solver, phase, coherence, valid, context):
    for method, result, inference, solve in solver(phase, coherence):
        if result.shape != phase.shape or not np.isfinite(result).all():
            raise ValueError(f"Invalid phase in {context}, {method}")
        error = np.abs(mcf.wrap(result[valid].astype(np.float64) - phase[valid]))
        error_max = float(error.max())
        if error_max > 0.01:
            raise ValueError(f"Rewrapping gate failed in {context}, {method}: {error_max:.4g} rad")
        yield method, result, dict(inference_s=inference, solve_s=solve, rewrap_max=error_max)


def gulf_run(out, tiles, pair, solvers, args):
    closure_rows, injection_rows, pair_rows = [], [], []
    models = {}
    examples = {min(tiles, key=lambda t: t["mean_abs_wrapped_grad_rad_px"])["tile"],
                max(tiles, key=lambda t: t["mean_abs_wrapped_grad_rad_px"])["tile"]}
    for tile in tiles:
        tid = tile["tile"]
        print(f"Gulf tile {tid} ({tile['wrapped_gradient_stratum']} wrapped gradient)", flush=True)
        phases, coherences, valid = (tile[key] for key in ("psi", "coherence", "valid"))
        coh = coherences.min(axis=0)
        # Stable common reference for injection differences uses the original data only.
        ref = anchor_mask(coh, valid)
        median_coh = float(np.median(coh[valid]))
        coh_stratum = "0.30–0.50" if median_coh < 0.5 else "0.50–0.70" if median_coh < 0.7 else "0.70–1.00"
        group = dict(tile=tid, wrapped_gradient_stratum=tile["wrapped_gradient_stratum"],
                     mean_abs_wrapped_grad_rad_px=tile["mean_abs_wrapped_grad_rad_px"],
                     retained=tile["retained"], common_coherence=median_coh, coherence_stratum=coh_stratum)
        example = {"psi": phases, "coherence": coherences, "valid": valid, "injection_anchor": ref}
        valid_loops = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
        density = [float(np.count_nonzero(mcf.residues(phase)[valid_loops])/valid_loops.sum())
                   if valid_loops.any() else None for phase in phases]
        for run, checkpoint in solvers:
            solver = models[run] if run in models else Solver(checkpoint, args)
            models[run] = solver
            solutions = defaultdict(list)
            for index, (phase, pair_coh) in enumerate(zip(phases, coherences)):
                context = f"tile {tid}, {run}, pair {index}"
                for method, result, runtime in checked_solutions(solver, phase, pair_coh, valid, context):
                    solutions[method].append(result)
                    pair_rows.append(dict(group, run=run, method=method, pair=index,
                                          pair_coherence=float(np.median(pair_coh[valid])),
                                          input_residue_density=density[index],
                                          **runtime))
            for method, unwrapped in solutions.items():
                summary, cycles = closure_stats(unwrapped, phases, valid)
                closure_rows.append(dict(group, run=run, method=method, **summary))
                if tid in examples:
                    example[f"closure_{run}_{method}"] = cycles
            for kind in ("smooth", "dense", "mixed"):
                truth = injected_phase(tid, kind)
                grad = np.r_[np.diff(truth, axis=0).ravel(), np.diff(truth, axis=1).ravel()]
                above_pi = float(np.mean(np.abs(grad) >= np.pi))
                # Equivalent to multiplying the second SLC by exp(-i*truth) at
                # each native pixel of its look block before forming A*conj(B).
                injected, _ = phase_input(tile["igram"][pair] * np.exp(1j*truth), coherences[pair])
                for method, result, runtime in checked_solutions(
                    solver, injected, coherences[pair], valid, f"tile {tid}, {run}, {kind} injection"
                ):
                    scores, error = injection_residual(result, solutions[method][pair], truth, ref, valid)
                    injection_rows.append(dict(group, run=run, method=method, field=kind, pair=pair,
                                               injected_edges_above_pi=above_pi, **scores, **runtime))
                    if tid in examples:
                        example[f"truth_{kind}"] = truth.astype(np.float32)
                        example[f"error_{kind}_{run}_{method}"] = error.astype(np.float32)
        if tid in examples:
            np.savez_compressed(out / f"tile_{tid:02d}.npz", **example)
        for filename, rows in (("closure.csv", closure_rows), ("injection.csv", injection_rows),
                               ("pair_diagnostics.csv", pair_rows)):
            write_rows(out / filename, rows)
    return closure_rows, injection_rows


def gulf_summary(rows, metric, failure, facet):
    groups = defaultdict(list)
    for row in rows:
        if row[metric] is None:
            continue
        group = (row["run"], row["method"])
        for stratum in ("all", f"{facet}={row[facet]}", f"coherence={row['coherence_stratum']}"):
            groups[(*group, stratum)].append(row[metric])
    summary = []
    for (run, method, stratum), values in sorted(groups.items()):
        tail = metrics.tail_summary(values)
        # Use the same finite-sample CVaR as the paired calculation, including ties.
        tail["cvar95"] = float(np.mean(sorted(values)[-((len(values)+19)//20):]))
        summary.append(dict(run=run, method=method, stratum=stratum, endpoint=metric,
                            failure_threshold=failure,
                            failure_frequency=float(np.mean(np.asarray(values) >= failure)) if failure is not None else None,
                            **tail))
    return summary


def paired_interaction(rows, metric, facet, failure=None):
    """Bootstrap spatial tiles, keeping methods, fields and fixed seeds paired."""
    arms = {r["run"] for r in rows if r["run"].startswith("adapted")}
    if not arms:
        return []
    values = defaultdict(dict)
    for row in rows:
        if row["method"] in ("signed", "neutral_cost") and row[metric] is not None:
            key = (row["tile"], row[facet])
            values[key][row["run"], row["method"]] = row[metric]
    rng = np.random.default_rng(43119)
    output = []
    for stratum in ["all", *sorted({s for _, s in values})]:
        matched = defaultdict(list)
        for (tile, level), runs in values.items():
            if stratum != "all" and stratum != level:
                continue
            names = ["frozen", *sorted(arms)]
            matched[tile].append([[runs[run, "signed"], runs[run, "neutral_cost"]] for run in names])
        if not matched:
            continue
        matrix = np.array(list(matched.values()))
        def statistic(sample):
            # Average the worst 5% of matched spatial tile/field errors, per arm.
            flat = sample.reshape(-1, len(arms)+1, 2)
            n_tail = (len(flat)+19)//20
            if failure is None:
                tail = np.sort(flat, axis=0)[-n_tail:].mean(axis=0)
            else:
                tail = (flat >= failure).mean(axis=0)
            gains = tail[:, 1] - tail[:, 0]
            return np.r_[gains, gains[1:].mean()-gains[0]]
        estimates = statistic(matrix)
        interval = None
        if len(matrix) >= 5:
            draws = np.stack([statistic(matrix[rng.integers(len(matrix), size=len(matrix))])
                              for _ in range(10000)])
            interval = np.quantile(draws[:, -1], (0.025, 0.975)).tolist()
        endpoint = f"cvar95_{metric}" if failure is None else f"failure_frequency_{metric}"
        output.append(dict(stratum=stratum, tiles=len(matrix), endpoint=endpoint, failure_threshold=failure,
                           frozen_neutral_minus_signed=float(estimates[0]),
                           adapted_neutral_minus_signed=dict(zip(sorted(arms), estimates[1:-1].tolist())),
                           adaptation_by_signedness=float(estimates[-1]), ci95=interval))
    return output


def napa_run(out, data, solvers, args):
    phase, coherence, valid, anchor = (data[key] for key in ("psi", "coherence", "valid", "anchor"))
    station_rows, pairs, disagreements, runtimes = [], [], [], []
    models = {}
    maps = dict(psi=phase, coherence=coherence, valid=valid, anchor=anchor,
                latitude=data["latitude"], longitude=data["longitude"])
    station_audit = data["station_audit"]
    used = [s for s in station_audit if s["usable"]]
    meters_per_rad = data["wavelength"] / (4*np.pi)
    components, _ = ndimage.label(valid)
    for run, checkpoint in solvers:
        print(f"South Napa {run}", flush=True)
        solver = models[run] if run in models else Solver(checkpoint, args)
        models[run] = solver
        solutions = {}
        for method, result, runtime in checked_solutions(solver, phase, coherence, valid, run):
            solutions[method] = result
            runtimes.append(dict(run=run, method=method, **runtime))
            phase_offset = np.median(result[anchor])
            maps[f"{run}_{method}"] = np.where(valid, result-phase_offset, np.nan).astype(np.float32)
            estimates = {}
            for station in used:
                name, y, x = station["station"], station["row"], station["col"]
                estimate = float((result[y, x]-phase_offset) * meters_per_rad)
                estimates[name] = estimate
                station_rows.append(dict(run=run, method=method, station=name, coherence=coherence[y, x],
                                         component=int(components[y,x]), phase_ref_los_m=estimate,
                                         gnss_absolute_los_m=station["gnss_los_away_m"]))
            # Station-pair differencing cancels the unknown phase offset without
            # using any validation station to fit the reference for the maps.
            for a, b in itertools.combinations(used, 2):
                sa, sb = a["station"], b["station"]
                gnss = b["gnss_los_away_m"]-a["gnss_los_away_m"]
                radar = estimates[sb]-estimates[sa]
                pairs.append(dict(run=run, method=method, station_a=sa, station_b=sb,
                                  same_valid_component=bool(components[a["row"],a["col"]] ==
                                                            components[b["row"],b["col"]]),
                                  gnss_los_difference_m=gnss, sar_los_difference_m=radar,
                                  residual_m=radar-gnss,
                                  half_fringe_exceedance=abs(radar-gnss) >= data["wavelength"]/4))
        if "signed" in solutions:
            diff = np.rint((solutions["signed"]-solutions["neutral_cost"])/mcf.TWO_PI).astype(np.int32)
            offsets, counts = np.unique(diff[anchor], return_counts=True)
            diff -= offsets[np.argmax(counts)]
            maps[f"{run}_signed_minus_neutral_cycles"] = diff
            for station in used:
                y, x = station["row"], station["col"]
                disagreements.append(dict(run=run, station=station["station"], delta_cycles=int(diff[y, x])))
    for file, rows in (("stations.csv", station_rows), ("station_pairs.csv", pairs),
                       ("station_disagreement.csv", disagreements), ("runtime.csv", runtimes)):
        write_rows(out / file, rows)
    np.savez_compressed(out / "napa_maps.npz", **maps)
    return dict(stations=len(used), station_pairs=napa_pair_summary(pairs),
                station_disagreement=[dict(run=run, n=sum(r["run"] == run and r["delta_cycles"] != 0
                                                          for r in disagreements))
                                      for run in sorted({r["run"] for r in disagreements})])


def napa_pair_summary(pairs):
    """Use supported comparisons as the main GNSS endpoint."""
    def statistics(records):
        residual = np.array([r["residual_m"] for r in records])
        return dict(n_station_pairs=len(records),
                    rmse_m=float(np.sqrt(np.mean(residual**2))) if records else None,
                    mae_m=float(np.mean(np.abs(residual))) if records else None,
                    half_fringe_frequency=float(np.mean([r["half_fringe_exceedance"] for r in records]))
                    if records else None)

    by_method = defaultdict(list)
    for pair in pairs:
        by_method[pair["run"], pair["method"]].append(pair)
    reports = []
    for (run, method), records in sorted(by_method.items()):
        connected = [r for r in records if r["same_valid_component"]]
        crossed = [r for r in records if not r["same_valid_component"]]
        reports.append(dict(run=run, method=method, **statistics(connected),
                            cross_component=statistics(crossed)))
    return reports


def checkpoints(args):
    if args.source is None:
        raise ValueError("Pass the frozen three-class C-band checkpoint as --source")
    source_hash = sha256(args.source)
    source = load_checkpoint(args.source)
    if source["config"]["model"]["decoder"]["out_channels"] != 6 or "lbdlpu_training" in source:
        raise ValueError("--source must be the original three-class C-band checkpoint")
    input_grad = source["config"]["data"]["input_grad"]
    del source
    info = {"frozen": dict(path=str(args.source), sha256=source_hash)}
    seeds = set()
    index_hashes = set()
    edge_targets = set()
    for path in args.adapted:
        item = load_checkpoint(path)
        training = item["lbdlpu_training"]
        seed = training["seed"]
        if (training["source_sha256"] != source_hash or training["classes"] != 3
                or item["config"]["model"]["decoder"]["out_channels"] != 6
                or item["config"]["data"]["input_grad"] != input_grad or training["limit"] is not None
                or seed in seeds):
            raise ValueError(f"Invalid or duplicated full-data three-class checkpoint: {path}")
        info[f"adapted{seed}"] = dict(path=str(path), sha256=sha256(path), training=training)
        seeds.add(seed)
        index_hashes.add(training["index_sha256"])
        edge_targets.add(training.get("edge_target", "released"))
    if len(index_hashes) > 1 or len(edge_targets) > 1 or (not args.diagnostic and seeds != {42, 43, 44}):
        raise ValueError("Use the three-class runs for seeds 42–44 from one LB-DLPU release and edge-target protocol")
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/real"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", choices=("gulf", "napa"), required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--adapted", nargs="*", type=Path, default=[])
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gulf-looks", choices=("8x3", "16x6"), default="8x3")
    parser.add_argument("--napa-look", type=int, choices=(12, 16, 24), default=12)
    parser.add_argument("--snaphu-cost", choices=("smooth", "defo"), default="smooth")
    parser.add_argument("--snaphu-looks", type=float, default=1)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--skip-snaphu", action="store_true", help="diagnostic run only")
    parser.add_argument("--limit-tiles", type=int, help="Gulf diagnostic only, use the first N planned tile locations")
    args = parser.parse_args()
    args.diagnostic = args.skip_snaphu or args.limit_tiles is not None or args.napa_look == 24
    if args.batch_size < 1 or args.snaphu_looks <= 0 or (args.limit_tiles is not None and args.limit_tiles < 1):
        parser.error("batch size, SNAPHU looks, and any tile limit must be positive")
    run_info = {} if args.preflight else checkpoints(args)
    if not args.preflight and not args.skip_snaphu and not baselines.snaphu_available():
        parser.error("Install the snaphu package in the server environment before running")
    folder = args.data / ("gulf_coast" if args.case == "gulf" else "south_napa")
    if args.case == "napa" and not folder.is_dir():
        folder = args.data / "south_nepa"
    manifest = dict(case=args.case, complete=False, preflight=args.preflight, diagnostic=args.diagnostic,
                    data=str(folder), checkpoints=run_info, cost_scale=1000,
                    device=args.device, batch_size=args.batch_size, torch=torch.__version__,
                    numpy=np.__version__, snaphu=dict(cost=args.snaphu_cost, looks=args.snaphu_looks,
                                                    included=not args.skip_snaphu, init="mcf"),
                    inputs={str(p.relative_to(folder)): {"bytes": p.stat().st_size, **(
                        {"sha256": sha256(p)} if p.suffix in (".ann", ".tenv3") else {})}
                            for p in sorted(folder.rglob("*")) if p.is_file()})
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "manifest.json", manifest)
    solvers = [("baseline", None), *((run, entry["path"]) for run, entry in run_info.items())]
    if args.case == "gulf":
        looks = tuple(int(x) for x in args.gulf_looks.split("x"))
        tiles, candidates, pair, terciles = gulf_inputs(folder / "uavsar", looks, args.limit_tiles)
        write_rows(args.out / "tile_audit.csv", candidates)
        manifest.update(looks_azimuth_range=looks, slab_shape=[TILE, TILE], tile_count=len(tiles),
                        pairs=[[GULF_ACQUISITIONS[i], GULF_ACQUISITIONS[j]] for i,j in GULF_PAIRS],
                        injection_pair_index=pair, wrapped_gradient_cutoffs_rad_px=terciles,
                        wrapped_gradient="Observable wrapped phase gradient, includes phase noise",
                        low_observed_closure_screen_rad=CLOSURE_PHASE_LIMIT,
                        look_sensitivity="Fixed tile centres, output shape fixed, ground footprint changes",
                        injection_scope="Differential recovery on unknown real phase using the same original solver arm",
                        coherence_cutoff=0.30, minimum_valid_fraction=0.10,
                        flattening="Input BU stack. No additional DEM or flat-earth correction applied.")
        if not args.preflight:
            closure, injection = gulf_run(args.out, tiles, pair, solvers, args)
            gradient = "wrapped_gradient_stratum"
            core = "low_closure_jump_density"
            summary = dict(closure=gulf_summary(closure, "jump_density", 0.01, gradient),
                           closure_low_observed_phase=gulf_summary(closure, core, None, gradient),
                           injection_slip=gulf_summary(injection, "slip", 0.05, "field"),
                           injection_rmse=gulf_summary(injection, "rmse", mcf.TWO_PI, "field"),
                           injection_edge_cycles=gulf_summary(injection, "edge_cycle_error_fraction", None, "field"),
                           closure_interaction=paired_interaction(closure, "jump_density", gradient) +
                                               paired_interaction(closure, "jump_density", gradient, 0.01),
                           closure_low_observed_phase_interaction=paired_interaction(closure, core, gradient),
                           injection_rmse_interaction=paired_interaction(injection, "rmse", "field") +
                                                      paired_interaction(injection, "rmse", "field", mcf.TWO_PI),
                           injection_slip_interaction=paired_interaction(injection, "slip", "field") +
                                                      paired_interaction(injection, "slip", "field", 0.05))
            write_json(args.out / "summary.json", summary)
    else:
        data = napa_inputs(folder, args.napa_look)
        write_rows(args.out / "station_audit.csv", data["station_audit"])
        manifest.update(looks_on_ground_grid=args.napa_look, crop_bounds_deg=NAPA_BOUNDS,
                        dates=data["dates"], wavelength_m=data["wavelength"],
                        coherence_cutoff=0.25, valid_fraction=float(data["valid"].mean()),
                        shapes=list(data["psi"].shape), los="Positive away from radar, JPL aircraft-to-ground ENU",
                        gnss="Acquisition-day IGS20 daily solutions, gauge-free differences within the same valid component")
        if not args.preflight:
            write_json(args.out / "summary.json", napa_run(args.out, data, solvers, args))
    manifest["complete"] = True
    write_json(args.out / "manifest.json", manifest)
    print(args.out, flush=True)


if __name__ == "__main__":
    main()
