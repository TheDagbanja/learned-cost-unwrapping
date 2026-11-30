"""Test steep injected increments on archived UAVSAR interferogram patches."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np

from scripts.lbdlpu_experiment import sha256, write_json
from scripts.run_transfer_diagnostics import DiagnosticSolver, SOURCE_HASH, injection_template
from scripts.run_uavsar_real import (
    TILE, anchor_mask, checked_solutions, checkpoints, injection_residual, write_rows,
)
from src import mcf


GROUPS = ("B_445d", "C_246d")
GRADES = (1., 1.5)


def select_patches(root, group, count):
    paths = sorted(root.glob(f"{group}_*.h5"))
    rng = np.random.default_rng(np.random.SeedSequence([20261127, GROUPS.index(group)]))
    kept = []
    for position in rng.permutation(len(paths)):
        path = paths[position]
        with h5py.File(path) as h:
            row, col = (int(h.attrs[k]) for k in ("row0", "col0"))
            psi, coherence = (np.asarray(h[k], dtype=np.float32) for k in ("psi", "coherence"))
        if any(abs(row-r) < TILE and abs(col-c) < TILE for r, c in kept):
            continue
        if psi.shape != (TILE, TILE) or coherence.shape != psi.shape:
            raise ValueError(f"Unexpected patch grid: {path}")
        template, support = injection_template(rng, "fault")
        valid = np.isfinite(psi) & np.isfinite(coherence) & (coherence >= .30)
        anchor_valid = valid & ~support
        if valid.mean() < .10 or valid[support].mean() < .10 or anchor_valid.sum() < 9:
            continue
        anchor = anchor_mask(coherence, anchor_valid)
        yield (path, np.where(np.isfinite(psi), psi, 0),
               np.where(np.isfinite(coherence), coherence, 0), valid, anchor, template)
        kept.append((row, col))
        if len(kept) == count:
            return
    raise ValueError(f"Only {len(kept)} eligible non-overlapping patches in group {group}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--adapted", type=Path, nargs="+", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--tiles-per-group", type=int, default=8)
    args = p.parse_args()
    args.diagnostic = False
    if args.tiles_per_group <= 0 or sha256(args.source) != SOURCE_HASH:
        p.error("Use a positive patch count and the verified source checkpoint")
    info = checkpoints(args)
    if any(r["training"].get("edge_target") != "observed-congruent"
           for name, r in info.items() if name != "frozen"):
        p.error("Use the three corrected observation-congruent checkpoints")
    solvers = {run: DiagnosticSolver(record["path"], args) for run, record in info.items()}
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = dict(complete=False, checkpoints=info, groups=GROUPS, gradient_over_pi=GRADES,
                    tiles_per_group=args.tiles_per_group, injection_family="fault",
                    scope="Increment recovery on archived wrapped products at native archived coherence")
    write_json(args.out / "manifest.json", manifest)
    rows = []
    effects = defaultdict(list)
    for group in GROUPS:
        for path, psi, coherence, valid, anchor, template in select_patches(args.data, group, args.tiles_per_group):
            print(group, path.name, flush=True)
            for run, solver in solvers.items():
                label, original, _ = next(checked_solutions(solver, psi, coherence, valid, path.name))
                assert label == "signed"
                for grade in GRADES:
                    signal = template * np.pi * grade
                    injected = mcf.wrap(psi.astype(np.float64)+signal).astype(np.float32)
                    _, result, _ = next(checked_solutions(solver, injected, coherence, valid, path.name))
                    scores, _ = injection_residual(result, original, signal, anchor, valid)
                    rows.append(dict(group=group, tile=path.stem, run=run, grade=grade,
                                     median_coherence=float(np.median(coherence[valid])), **scores))
            write_rows(args.out / "per_tile.csv", rows)
    frozen = {(r["tile"], r["grade"]): r for r in rows if r["run"] == "frozen"}
    for r in rows:
        if r["run"] != "frozen":
            prior = frozen[r["tile"], r["grade"]]
            effects[r["group"], r["grade"], r["run"]].append(
                (r["slip"]-prior["slip"], r["rmse"]-prior["rmse"]))
    write_json(args.out / "report.json", [
        dict(group=g, grade=a, run=r, n=len(diff), mean_slip_gap=float(np.mean(diff, axis=0)[0]),
             mean_rmse_gap_rad=float(np.mean(diff, axis=0)[1]),
             fraction_lower_slip=float(np.mean(np.asarray(diff)[:, 0] < 0)))
        for (g, a, r), diff in sorted(effects.items())
    ])
    manifest["complete"] = True
    write_json(args.out / "manifest.json", manifest)


if __name__ == "__main__":
    main()
