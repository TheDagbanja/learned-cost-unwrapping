"""Cross two phase references with three datum rules on dense LB-DLPU scenes."""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np

from src import mcf, metrics


ARMS = ("neutral_cost", "signed")
CONVENTIONS = {
    "mean_aligned": "Round the estimate-minus-clean residual after subtracting its valid-pixel mean.",
    "lift_mean_aligned": "Apply the same mean datum to the estimate-minus-observation-congruent-lift residual.",
    "clean_anchored": "Round the estimate-minus-clean residual to cycles and remove the first valid pixel's cycle.",
    "anchored": "Count integer errors against the observation-congruent lift after matching the first valid pixel.",
    "clean_modal": "Round the estimate-minus-clean residual to cycles and remove its modal integer offset.",
    "modal_aligned": "Count integer errors against the same lift after removing the most frequent integer offset.",
}


def slip_fractions(prediction, scene):
    """Use the same valid pixels in all comparisons and one fixed anchor per scene."""
    valid = scene["valid"]
    prediction = np.asarray(prediction[valid], dtype=np.float64)
    reference = np.asarray(scene["phi"][valid], dtype=np.float64)
    wrapped = np.asarray(scene["psi"][valid], dtype=np.float64)
    if not reference.size or not all(np.isfinite(x).all() for x in (prediction, reference, wrapped)):
        raise ValueError(f"Missing valid or finite phase in scene {scene['scene']}")

    lift = reference + mcf.wrap(wrapped - reference)
    branch_difference = (prediction - lift) / mcf.TWO_PI
    cycles = np.rint(branch_difference)
    if not np.allclose(branch_difference, cycles, atol=1e-5, rtol=0):
        raise ValueError(f"Prediction is not congruent with observation in scene {scene['scene']}")
    clean_cycles = np.rint((prediction - reference) / mcf.TWO_PI)
    _, clean_counts = np.unique(clean_cycles, return_counts=True)
    offsets, counts = np.unique(cycles, return_counts=True)
    return {
        "mean_aligned": float(np.mean(np.rint(metrics.aligned_residual(prediction, reference) / mcf.TWO_PI) != 0)),
        "lift_mean_aligned": float(np.mean(np.rint(metrics.aligned_residual(prediction, lift) / mcf.TWO_PI) != 0)),
        "clean_anchored": float(np.mean(clean_cycles != clean_cycles[0])),
        "anchored": float(np.mean(cycles != cycles[0])),
        "clean_modal": float(1 - clean_counts.max() / clean_cycles.size),
        "modal_aligned": float(1 - counts.max() / cycles.size),
        "rounded_reference_disagreement_pixels": int(np.count_nonzero(clean_cycles != cycles)),
        "anchor_cycle": int(cycles[0]),
        "modal_cycle": int(offsets[counts.argmax()]),
    }


def published_slips(evaluation, manifest):
    """Read paired, completed dense-scene outputs from the published evaluator."""
    if manifest.get("complete") is not True or manifest.get("split") != "test":
        raise ValueError("Expected a completed LB-DLPU test evaluation")
    if manifest.get("edge_target") != "observed-congruent" or manifest.get("limit") is not None:
        raise ValueError("Expected the full observation-congruent evaluation")
    runs = manifest["checkpoints"]
    seeds = {entry.get("training", {}).get("seed") for entry in runs.values()}
    if set(runs) != {"source3", "adapted3_seed42", "adapted3_seed43", "adapted3_seed44"} or seeds != {None, 42, 43, 44}:
        raise ValueError("Expected the frozen checkpoint and adapted seeds 42, 43 and 44")
    saved = defaultdict(dict)
    with (evaluation / "per_scene.csv").open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            run, arm, scene = (row[key] for key in ("run", "method", "scene"))
            if run not in runs or arm not in ARMS or row["difficulty"] != "dense":
                continue
            value = float(row["slip"])
            if scene in saved[run, arm] or not 0 <= value <= 1:
                raise ValueError(f"Duplicate or invalid slip for {run}/{arm}/{scene}")
            saved[run, arm][scene] = value
    dense_ids = set(saved["source3", "signed"])
    if len(dense_ids) != 275 or any(
        saved[run, arm].keys() != dense_ids for run in runs for arm in ARMS
    ):
        raise ValueError("Expected the same 275 dense scenes in every arm")
    return saved


def paired_summary(arms):
    """Summarize per-scene fractions with neutral-minus-signed as the benefit."""
    summary = {}
    for run, values in sorted(arms.items()):
        neutral, signed = (values[arm] for arm in ARMS)
        if not neutral or neutral.keys() != signed.keys():
            raise ValueError(f"Unpaired audit rows for {run}")
        delta = np.array([neutral[key] - signed[key] for key in sorted(neutral)])
        summary[run] = {
            "n": len(delta),
            "neutral_pct": float(100 * np.mean(list(neutral.values()))),
            "signed_pct": float(100 * np.mean(list(signed.values()))),
            "signed_benefit_pp": float(100 * delta.mean()),
        }
    frozen = summary["source3"]["signed_benefit_pp"]
    for run, result in summary.items():
        if run != "source3":
            result["adaptation_by_signedness_pp"] = result["signed_benefit_pp"] - frozen
    return summary


def replay_run(run, path, args, manifest, saved):
    import torch
    from tqdm import tqdm

    from scripts import lbdlpu_experiment as experiment
    from src import lbdlpu

    device = torch.device(args.device or manifest["device"])
    checkpoint = experiment.load_checkpoint(path)
    batches = experiment.loader(
        argparse.Namespace(data=args.data, limit=None, seed=42, workers=args.workers,
                           batch_size=manifest["batch_size"], edge_target=manifest["edge_target"]),
        "test", bool(checkpoint["config"]["data"]["input_grad"]),
    )
    dense_ids = sorted(saved["source3", "signed"])[:args.limit_dense]
    selected = set(dense_ids)
    if {row["id"] for row in batches.dataset.rows if row["difficulty"] == "dense"} != saved["source3", "signed"].keys():
        raise ValueError("Dense scene IDs disagree with the original evaluation")

    rows = []
    with torch.inference_mode():
        model, _, _ = experiment.model_from_checkpoint(checkpoint, device)
        del checkpoint
        model.eval()
        for batch in tqdm(batches, desc=run):
            if selected.isdisjoint(batch["scene"]):
                continue
            logits, _ = model.encode({"input": batch["input"].to(device)})
            probabilities = logits.reshape(len(logits), 2, 3, *logits.shape[-2:])
            probabilities = probabilities.double().softmax(dim=2).cpu().numpy()
            for scene, probability in zip(experiment.scenes(batch), probabilities):
                scene_id = scene["scene"]
                if scene_id not in selected:
                    continue
                first, second = lbdlpu.marginal_costs(probability, eps=manifest["eps"], clip=manifest["clip"])
                neutral = lbdlpu.average_directional_costs(first)
                for arm, costs in zip(ARMS, (neutral, first)):
                    prediction = lbdlpu.solve(scene["psi"], costs, second, cost_scale=manifest["cost_scale"])
                    rows.append({
                        "run": run, "arm": arm, "scene": scene_id,
                        "published_mean_aligned": saved[run, arm][scene_id],
                        **slip_fractions(prediction, scene),
                    })
            if len(rows) == len(dense_ids) * len(ARMS):
                break
    if len(rows) != len(dense_ids) * len(ARMS):
        raise ValueError(f"Incomplete dense-scene replay for {run}")
    return rows


def replay(args, manifest, saved):
    """Regenerate predictions with the original evaluator's batch and solver settings."""
    from scripts import lbdlpu_experiment as experiment

    checkpoints = manifest["checkpoints"]
    overrides = {}
    for entry in args.checkpoint:
        run, sep, path = entry.partition("=")
        if not sep or not path or run not in checkpoints or run in overrides:
            raise ValueError(f"Invalid checkpoint override: {entry}")
        overrides[run] = Path(path)
    paths = {run: overrides.get(run, Path(entry["path"])) for run, entry in checkpoints.items()}
    if experiment.sha256(args.data / "index.jsonl") != manifest["index_sha256"]:
        raise ValueError("Release index hash differs from the original evaluation")
    for run, path in paths.items():
        if experiment.sha256(path) != checkpoints[run]["sha256"]:
            raise ValueError(f"Checkpoint hash differs for {run}: {path}")
    if args.parallel_runs == 1:
        return [row for run, path in paths.items() for row in replay_run(run, path, args, manifest, saved)]
    with ProcessPoolExecutor(
        max_workers=args.parallel_runs, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        results = pool.map(replay_run, paths, paths.values(), repeat(args), repeat(manifest), repeat(saved))
        return [row for run_rows in results for row in run_rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", required=True, type=Path, help="completed corrected test directory")
    parser.add_argument("--out", required=True, type=Path, help="new audit output directory")
    parser.add_argument("--data", type=Path, help="pinned LB-DLPU root; omit to verify saved mean-aligned results only")
    parser.add_argument("--checkpoint", action="append", default=[], metavar="RUN=PATH",
                        help="relocate a checkpoint while keeping its recorded SHA-256")
    parser.add_argument("--device", help="override the evaluation device for replay")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--parallel-runs", type=int, choices=range(1, 5), default=1,
                        help="number of independent checkpoint replays to run concurrently on the chosen device")
    parser.add_argument("--limit-dense", type=int, help="replay only the first N dense scenes for a smoke check")
    args = parser.parse_args()
    if args.workers < 0 or (args.limit_dense is not None and not 1 <= args.limit_dense <= 275):
        parser.error("workers must be nonnegative and limit-dense must be between 1 and 275")
    manifest = json.loads((args.evaluation / "manifest.json").read_text(encoding="utf-8"))
    saved = published_slips(args.evaluation, manifest)
    summary = {
        "definitions": CONVENTIONS,
        "index_sha256": manifest["index_sha256"],
        "checkpoint_sha256": {run: entry["sha256"] for run, entry in manifest["checkpoints"].items()},
        "published_mean_aligned": paired_summary(
            {run: {arm: saved[run, arm] for arm in ARMS} for run in manifest["checkpoints"]}
        ),
    }
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.data is not None:
        rows = replay(args, manifest, saved)
        by_metric = {}
        for metric in CONVENTIONS:
            grouped = defaultdict(lambda: defaultdict(dict))
            for row in rows:
                grouped[row["run"]][row["arm"]][row["scene"]] = row[metric]
            by_metric[metric] = paired_summary(grouped)
        summary["replayed"] = by_metric
        summary["replay_device"] = args.device or manifest["device"]
        summary["replay_batch_size"] = manifest["batch_size"]
        summary["maximum_published_slip_discrepancy_pp"] = max(
            100 * abs(row["published_mean_aligned"] - row["mean_aligned"]) for row in rows
        )
        args.out.mkdir(parents=True, exist_ok=False)
        with (args.out / "per_scene.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    else:
        args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "report.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.out / "report.json")


if __name__ == "__main__":
    main()
