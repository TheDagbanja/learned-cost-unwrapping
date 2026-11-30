"""LB-DLPU input adapter and controlled learned MCF costs."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from src import mcf, metrics, utils


EDGE_TARGETS = ("released", "observed-congruent")


def observed_ambiguities(psi, phi):
    """Edge flow for the pointwise lift of the observations closest to truth.

    The lift has the observed wrapped phase and uses the clean simulated phase
    only to select its pointwise cycle. Its edge corrections cancel the input
    residues before any clipping for a particular head width.
    """
    psi = np.asarray(psi, dtype=np.float64)
    phi = np.asarray(phi, dtype=np.float64)
    lifted = phi + mcf.wrap(psi - phi)
    gx, gy = mcf.wrapped_gradients(psi)
    return tuple(np.rint((np.diff(lifted, axis=axis) - grad) / mcf.TWO_PI).astype(np.int64)
                 for axis, grad in ((1, gx), (0, gy)))


class LBDLPU(Dataset):
    """Read the frozen HDF5 release. Water is excluded from loss and scoring."""

    def __init__(self, root, split, input_grad=True, limit=None, *, edge_target="released"):
        if edge_target not in EDGE_TARGETS:
            raise ValueError(f"Unknown LB-DLPU edge target: {edge_target}")
        root = Path(root)
        self.input_grad = input_grad
        self.edge_target = edge_target
        with (root / "index.jsonl").open(encoding="utf-8") as stream:
            records = [json.loads(line) for line in stream if line.strip()]
        rows = sorted((row for row in records if row["split"] == split), key=lambda r: r["id"])
        ids = [row["id"] for row in rows]
        expected = {"train": 8000, "val": 1000, "test": 1000}[split]
        if len(ids) != expected or len(set(ids)) != expected:
            raise ValueError(f"Expected {expected} unique LB-DLPU {split} IDs, found {len(ids)}")
        self.rows = rows if limit is None else rows[:limit]
        self.paths = [root / "sim" / split / f"{row['id']}.h5" for row in self.rows]
        missing = [path for path in self.paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing {len(missing)} LB-DLPU patches, starting with {missing[0]}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with h5py.File(self.paths[index], "r") as patch:
            psi, phi, coherence = (patch[key][:].astype(np.float32)
                                   for key in ("psi", "phi", "coherence"))
            kx, ky = (patch[key][:].astype(np.int64) for key in ("kx", "ky"))
            valid = ~patch["water_mask"][:].astype(bool)
        if not valid.any() or not np.isfinite(phi[valid]).all():
            raise ValueError(f"Invalid reference in scene {row['id']}")
        if not np.isfinite(psi).all() or not np.isfinite(coherence).all():
            raise ValueError(f"Nonfinite wrapped phase or coherence in scene {row['id']}")
        if not ((np.abs(kx) <= 2).all() and (np.abs(ky) <= 2).all()):
            raise ValueError(f"Ambiguity outside the released label range in scene {row['id']}")
        if self.edge_target == "observed-congruent":
            kx, ky = observed_ambiguities(psi, np.where(valid, phi, psi))
        return {
            "input": utils.encode_input(torch.from_numpy(psi), include_grad=self.input_grad),
            "psi": psi, "phi": phi, "coherence": coherence, "valid": valid,
            "kx": kx, "ky": ky, "scene": row["id"], "sensor": row["sensor"],
            "difficulty": row["difficulty"], "looks": float(row["NL"]),
        }


def sign_neutral(prob):
    """Preserve P(0) and each P(|k|=j), assigning equal mass to the two signs."""
    return (prob + prob[:, ::-1]) * 0.5


def marginal_costs(prob, *, eps=1e-3, clip=8.0):
    """Return directional first and optional second marginal costs.

    For five classes the first unit uses the probability of either nonzero
    magnitude in that direction. The two-unit target cost uses P(k=+/-2).
    Project the second increment upward when necessary to encode a convex
    piecewise-linear cost with parallel arcs. Charge later units at that rate.
    With three classes the single-unit cost reproduces the original transform.
    """
    if prob.ndim != 4 or prob.shape[0] != 2 or prob.shape[1] not in (3, 5):
        raise ValueError("Expected probabilities of shape (2, 3 or 5, H, W)")

    def nll(p):
        return np.clip(-np.log(p + eps), 0.0, clip)

    center = prob.shape[1] // 2
    first, second = [], []
    for direction, interior in [(0, np.s_[:, :-1]), (1, np.s_[:-1, :])]:
        for sign in (1, -1):
            p1 = prob[direction, center + sign][interior]
            if center == 1:
                first.append(nll(p1))
            else:
                p2 = prob[direction, center + 2 * sign][interior]
                c1 = nll(p1 + p2)
                first.append(c1)
                second.append(np.maximum(c1, nll(p2) - c1))
    return first, second or None


def average_directional_costs(tier):
    """Remove sign preference while preserving each edge's mean arc cost.

    Apply to the converted, clipped marginal costs before integer rounding.
    Averaging both tiers preserves the ordering of the marginal costs.
    """
    horizontal = (tier[0] + tier[1]) * 0.5
    vertical = (tier[2] + tier[3]) * 0.5
    return [horizontal, horizontal, vertical, vertical]


def solve(psi, first, second=None, *, cost_scale=1000):
    """Solve on the common dual graph, with an optional convex second tier."""
    height, width = psi.shape
    dx, dy = mcf.wrapped_gradients(psi.astype(np.float64))
    residues = np.rint((dx[:-1] + dy[:, 1:] - dx[1:] - dy[:, :-1]) / mcf.TWO_PI).astype(int)
    if not residues.any():
        kx, ky = np.zeros_like(dx), np.zeros_like(dy)
    elif second is None:
        kx, ky = mcf._solve_min_cost_flow(
            height, width, residues, *first, cost_scale=cost_scale, backend="ortools"
        )
    else:
        n_nodes, supply, arcs1 = mcf._build_dual(height, width, residues, *first, cost_scale)
        _, _, arcs2 = mcf._build_dual(height, width, residues, *second, cost_scale)
        count = len(arcs1)
        capacity = height * width + 10
        flow = mcf._flows_ortools(
            n_nodes, supply, arcs1 + arcs2, capacity, [1] * count + [capacity] * count
        )
        kx, ky = np.zeros_like(dx), np.zeros_like(dy)
        for i, (_, _, _, _, (axis, row, col)) in enumerate(arcs1):
            (kx if axis == "x" else ky)[row, col] = flow[i] + flow[count + i]
    return mcf.integrate_gradients(dx + mcf.TWO_PI * kx, dy + mcf.TWO_PI * ky, ref=psi[0, 0])


def score(pred, scene):
    """Aligned phase and edge errors, excluding invalid pixels and edges."""
    psi, phi, valid = (scene[key] for key in ("psi", "phi", "valid"))
    if pred.shape != psi.shape or not np.isfinite(pred).all():
        raise ValueError(f"Invalid prediction for {scene['scene']}")
    residual = metrics.aligned_residual(pred[valid], phi[valid])
    cycles = np.rint(residual / mcf.TWO_PI)
    within = residual - mcf.TWO_PI * cycles
    result = {
        "rmse": float(np.sqrt(np.mean(residual**2))), "mae": float(np.mean(np.abs(residual))),
        "slip": float(np.mean(cycles != 0)), "eps": float(np.sqrt(np.mean(within**2))),
    }
    dx, dy = mcf.wrapped_gradients(psi.astype(np.float64))
    edge_x, edge_y = np.diff(pred, axis=1) - dx, np.diff(pred, axis=0) - dy
    mask_x, mask_y = valid[:, :-1] & valid[:, 1:], valid[:-1] & valid[1:]
    wrapped_error = np.concatenate((mcf.wrap(edge_x[mask_x]), mcf.wrap(edge_y[mask_y])))
    result["congruence"] = float(np.sqrt(np.mean(wrapped_error**2))) if len(wrapped_error) else None
    kx, ky = np.rint(edge_x / mcf.TWO_PI), np.rint(edge_y / mcf.TWO_PI)
    valid_loops = mask_x[:-1] & mask_x[1:] & mask_y[:, :-1] & mask_y[:, 1:]
    balance = kx[:-1] + ky[:, 1:] - kx[1:] - ky[:, :-1] + mcf.residues(psi.astype(np.float64))
    result["residues"] = int(np.count_nonzero(balance[valid_loops]))
    target = np.concatenate((scene["kx"][mask_x], scene["ky"][mask_y]))
    estimated = np.concatenate((kx[mask_x], ky[mask_y]))
    true_two, pred_two = np.abs(target) == 2, np.abs(estimated) == 2
    result.update(
        edges=int(target.size), true_two=int(true_two.sum()), pred_two=int(pred_two.sum()),
        correct_signed_two=int((true_two & (target == estimated)).sum()),
        wrong_sign_correct_magnitude=int(((target != 0) & (estimated == -target)).sum()),
        correct_sign_wrong_magnitude=int(
            ((target * estimated > 0) & (estimated != target)).sum()
        ),
        missed_cut=int(((target != 0) & (estimated == 0)).sum()),
        false_cut=int(((target == 0) & (estimated != 0)).sum()),
    )
    return result
