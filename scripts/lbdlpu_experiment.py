"""Cross-benchmark transfer and same-checkpoint signedness on LB-DLPU."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm

from src import baselines, lbdlpu, mcf, metrics, utils
from src.models.unwrapper import PhaseUnwrapper


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def new_directory(path):
    path.mkdir(parents=True, exist_ok=False)


def load_checkpoint(path):
    # The experiment uses torch.save archives. This check gives a clear error
    # for partially synced files before a model is allocated.
    if not zipfile.is_zipfile(path):
        raise ValueError(f"Missing, incomplete or non-archive PyTorch checkpoint: {path}")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    cfg = saved["config"]
    if cfg["model"]["decoder"]["head_type"] != "edge":
        raise ValueError(f"An edge-ambiguity checkpoint is required: {path}")
    return saved


def model_from_checkpoint(saved, device, *, expand=False):
    cfg = saved["config"]
    model_cfg = OmegaConf.create(cfg["model"])
    image_size = int(cfg["data"].get("img_size", 256))
    if image_size != 256:
        raise ValueError(f"Expected the original 256-pixel model, got {image_size}")
    channels = int(model_cfg.decoder.out_channels)
    if channels not in (6, 10) or (expand and channels != 6):
        raise ValueError(f"Unsupported checkpoint output shape: {channels} channels")
    input_grad = bool(cfg["data"]["input_grad"])
    if int(model_cfg.backbone.in_chans) != (4 if input_grad else 2):
        raise ValueError("Checkpoint input channel count disagrees with its saved preprocessing")
    model_cfg.backbone.pretrained_imagenet = False
    model_cfg.backbone.pretrained_synthetic = None
    model = PhaseUnwrapper(model_cfg=model_cfg, img_size=image_size)
    model.load_state_dict(saved["model"], strict=True)
    if expand:
        old = model.decoder.head
        new = torch.nn.Conv2d(old.in_channels, 10, kernel_size=1)
        # Preserve the three learned logits and initialize the two new classes
        # from the corresponding signed unit logit with a lower initial prior.
        with torch.no_grad():
            for direction in (0, 1):
                for dest, source in enumerate((0, 0, 1, 2, 2)):
                    src = direction * 3 + source
                    dst = direction * 5 + dest
                    new.weight[dst].copy_(old.weight[src])
                    new.bias[dst].copy_(old.bias[src] - (4.0 if dest in (0, 4) else 0.0))
        model.decoder.head = new
        model_cfg.decoder.out_channels = 10
        model_cfg.decoder.num_classes = 5
    return model.to(device), OmegaConf.to_container(model_cfg, resolve=True), input_grad


def loader(args, split, input_grad=True, *, shuffle=False):
    dataset = lbdlpu.LBDLPU(args.data, split, input_grad, args.limit,
                            edge_target=getattr(args, "edge_target", "released"))
    generator = torch.Generator().manual_seed(args.seed) if shuffle else None
    return DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers,
                      shuffle=shuffle, generator=generator)


def masked_focal(logits, batch, classes, device):
    valid = batch["valid"].to(device)
    weights = torch.tensor([8.0] * classes, device=device)
    center = classes // 2
    weights[center] = 1.0
    shaped = logits.float().reshape(logits.shape[0], 2, classes, *logits.shape[-2:])
    masks = [valid[:, :, :-1] & valid[:, :, 1:], valid[:, :-1, :] & valid[:, 1:, :]]
    predictions = [shaped[:, 0, :, :, :-1], shaped[:, 1, :, :-1, :]]
    logp = []
    for key, values, mask in zip(("kx", "ky"), predictions, masks):
        labels = (batch[key].to(device).clamp(-center, center) + center)[mask]
        log_probs = F.log_softmax(values.movedim(1, -1)[mask], dim=-1)
        true_logp = log_probs.gather(1, labels[:, None]).squeeze(1)
        logp.append(-weights[labels] * (1 - true_logp.exp()).square() * true_logp)
    return torch.cat(logp)


def fit(args):
    utils.set_seed(args.seed)
    device = torch.device(args.device)
    saved = load_checkpoint(args.source)
    if int(saved["config"]["model"]["decoder"]["out_channels"]) != 6:
        raise ValueError("Adaptation requires the original three-class C-band checkpoint")
    model, model_cfg, input_grad = model_from_checkpoint(saved, device, expand=args.classes == 5)
    model.set_adaptation_mode("pretrain")
    train = loader(args, "train", input_grad, shuffle=True)
    val = loader(args, "val", input_grad)
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=args.lr, weight_decay=0.05)
    amp = args.amp and device.type == "cuda"
    if hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=amp)
    new_directory(args.out)
    provenance = {
        "kind": "adapted", "seed": args.seed, "classes": args.classes, "epochs": args.epochs,
        "source_sha256": sha256(args.source), "index_sha256": sha256(args.data / "index.jsonl"),
        "limit": args.limit, "lr": args.lr, "amp": amp, "batch_size": args.batch_size,
        "weight_decay": 0.05, "checkpoint_rule": "fixed final epoch", "edge_target": args.edge_target,
    }
    write_json(args.out / "training_protocol.json", provenance)
    history = []
    for epoch in range(1, args.epochs + 1):
        for mode, batches in (("train", train), ("val", val)):
            training = mode == "train"
            model.train(training)
            total, edges = 0.0, 0
            for batch in tqdm(batches, desc=f"{mode} {epoch}/{args.epochs}"):
                if training:
                    optimizer.zero_grad(set_to_none=True)
                with torch.set_grad_enabled(training), torch.autocast(device.type, enabled=amp):
                    logits, _ = model.encode({"input": batch["input"].to(device)})
                    losses = masked_focal(logits, batch, args.classes, device)
                    if not losses.numel():
                        continue
                    loss = losses.mean()
                if training:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                total += float(loss.detach()) * losses.numel()
                edges += losses.numel()
            if edges == 0:
                raise ValueError(f"No valid edges in {mode}")
            history.append({"epoch": epoch, "split": mode, "focal": total / edges, "edges": edges})
            write_json(args.out / "history.json", history)
            print(f"{mode} epoch {epoch}: focal={total / edges:.6f}", flush=True)
    staging = args.out / "final.partial"
    torch.save({"model": model.state_dict(), "config": {
        "model": model_cfg, "data": {"img_size": 256, "input_grad": input_grad}
    }, "lbdlpu_training": provenance}, staging)
    staging.replace(args.out / "final.pt")


def scenes(batch):
    for index in range(len(batch["scene"])):
        scene = {key: value[index] for key, value in batch.items() if key != "input"}
        for key, value in scene.items():
            if isinstance(value, torch.Tensor):
                scene[key] = value.item() if value.ndim == 0 else value.numpy()
        yield scene


def snaphu(scene, spec):
    looks = scene["looks"] if spec["looks"] == "scene" else spec["looks"]
    return baselines.snaphu_unwrap(scene["psi"], coherence=scene["coherence"],
                                  nlooks=looks, cost=spec["cost"])


def calibrate(args):
    if not baselines.snaphu_available():
        raise RuntimeError("Install the SNAPHU Python package to calibrate the baseline")
    batches = loader(args, "val")
    specs = [{"cost": cost, "looks": looks} for cost in ("smooth", "defo")
             for looks in (1.0, 4.0, 8.0, 16.0, "scene")]
    errors = [[] for _ in specs]
    for batch in tqdm(batches, desc="SNAPHU validation"):
        for scene in scenes(batch):
            phi, valid = scene["phi"], scene["valid"]
            for spec, scores in zip(specs, errors):
                pred = snaphu(scene, spec)
                residual = metrics.aligned_residual(pred[valid], phi[valid])
                scores.append(float(np.sqrt(np.mean(residual**2))))
    ranked = sorted([{**spec, "mean_rmse": float(np.mean(err)), "n": len(err)}
                     for spec, err in zip(specs, errors)], key=lambda row: row["mean_rmse"])
    if not all(np.isfinite(row["mean_rmse"]) for row in ranked):
        raise RuntimeError("SNAPHU calibration produced a nonfinite mean")
    new_directory(args.out)
    write_json(args.out / "snaphu.json", {
        "split": "val", "information": "supplied simulated coherence", "initialization": "mcf",
        "index_sha256": sha256(args.data / "index.jsonl"), "limit": args.limit,
        "selected": ranked[0], "candidates": ranked,
    })


def phase_summary(values):
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    tail_size = (n + 19) // 20
    return np.array([
        np.mean(values), np.quantile(values, .95), np.quantile(values, .99),
        np.sort(values)[-tail_size:].mean(), np.mean(values >= mcf.TWO_PI),
    ])


PHASE_METRICS = ("mean_rmse", "p95", "p99", "cvar95", "cat_rmse_2pi")
PAIRED_METRICS = (*PHASE_METRICS, "cat_slip_005")
EDGE_COUNTS = (
    "edges", "true_two", "pred_two", "correct_signed_two",
    "wrong_sign_correct_magnitude", "correct_sign_wrong_magnitude", "missed_cut", "false_cut",
)
METHOD_NAMES = ("signed", "neutral", "neutral_cost")
CSV_FIELDS = (
    "scene", "sensor", "difficulty", "run", "method", "runtime_s", "model_s",
    "rmse", "mae", "slip", "eps", "congruence", "residues", *EDGE_COUNTS,
)


def paired_report(candidate, reference, draws, rng, tiles):
    candidate = sorted(candidate, key=lambda r: r["scene"])
    reference = sorted(reference, key=lambda r: r["scene"])
    ids = [r["scene"] for r in candidate]
    if ids != [r["scene"] for r in reference] or len(ids) != len(set(ids)):
        raise ValueError("Paired comparison requires one aligned row per scene and arm")
    a, b = (np.array([r["rmse"] for r in rows]) for rows in (candidate, reference))
    slips_a, slips_b = (np.array([r["slip"] >= .05 for r in rows]) for rows in (candidate, reference))

    def difference(indices):
        phase = phase_summary(b[indices]) - phase_summary(a[indices])
        return np.append(phase, slips_b[indices].mean() - slips_a[indices].mean())

    group_indices = []
    if tiles:
        by_tile = defaultdict(list)
        for index, name in enumerate(ids):
            by_tile[tiles[name]].append(index)
        group_indices = [np.array(v) for v in by_tile.values()]
    delta = difference(slice(None))
    ci = None
    # One tile cannot estimate a between-tile interval; report the effect only.
    if draws and len(a) >= 2 and (not tiles or len(group_indices) >= 2):
        samples = []
        for _ in range(draws):
            if tiles:
                selections = rng.integers(len(group_indices), size=len(group_indices))
                indices = np.concatenate([group_indices[i] for i in selections])
            else:
                indices = rng.integers(len(a), size=len(a))
            samples.append(difference(indices))
        ci = dict(zip(PAIRED_METRICS, np.quantile(samples, [.025, .975], axis=0).T.tolist()))
    leave_one_tile = {}
    if tiles and len(group_indices) >= 2:
        for tile, indices in zip(by_tile, group_indices):
            keep = np.ones(len(a), dtype=bool)
            keep[indices] = False
            leave_one_tile[tile] = dict(zip(PAIRED_METRICS, difference(keep).tolist()))
    return {
        "n": len(a), "reference_minus_candidate": dict(zip(PAIRED_METRICS, delta.tolist())),
        "ci95": ci, "tiles": len(group_indices) if tiles else None,
        "bootstrap": "paired DEM-tile clusters" if tiles else "paired scenes conditional on the fixed test split",
        "leave_one_tile_out": leave_one_tile, "candidate_win_fraction": float(np.mean(a < b)),
    }


def report(rows, args, tiles):
    grouped = defaultdict(list)
    for row in rows:
        for group in ("all", "sensor/" + row["sensor"], "difficulty/" + row["difficulty"],
                      row["sensor"] + "/" + row["difficulty"]):
            grouped[group, row["run"], row["method"]].append(row)
    summaries, comparisons, other_comparisons = [], [], []
    rng = np.random.default_rng(args.seed)
    for (group, run, method), values in sorted(grouped.items()):
        summary = dict(zip(PHASE_METRICS, phase_summary([r["rmse"] for r in values]).tolist()))
        for field in ("mae", "slip", "eps", "residues", "runtime_s", "model_s"):
            summary[field] = float(np.mean([r[field] for r in values]))
        congruence = [r["congruence"] for r in values if r["congruence"] is not None]
        summary["congruence"] = float(np.mean(congruence)) if congruence else None
        summary["cat_slip_005"] = float(np.mean([r["slip"] >= .05 for r in values]))
        counts = {field: sum(r[field] for r in values) for field in EDGE_COUNTS}
        correct = counts["correct_signed_two"]
        summaries.append({
            "group": group, "run": run, "method": method, "n": len(values), **summary, **counts,
            "signed_two_precision": correct / counts["pred_two"] if counts["pred_two"] else None,
            "signed_two_recall": correct / counts["true_two"] if counts["true_two"] else None,
        })
        if method in ("signed", "signed_linear"):
            for control in ("neutral", "neutral_cost"):
                alternate = method.replace("signed", control)
                key = (group, run, alternate)
                if key in grouped:
                    comparisons.append({
                        "group": group, "run": run, "cost": method, "control": alternate,
                        **paired_report(values, grouped[key], args.bootstrap, rng, tiles),
                    })
        if method == "signed":
            references = []
            if run == "source3":
                references.extend(("baseline", method) for method in ("unit_mcf", "snaphu"))
            if run.startswith("adapted"):
                references.append(("source3", "signed"))
            if run.startswith("adapted5"):
                references.extend(((run, "signed_linear"), (run.replace("adapted5", "adapted3", 1), "signed")))
            for ref_run, ref_method in references:
                key = (group, ref_run, ref_method)
                if key in grouped:
                    other_comparisons.append({
                        "group": group, "candidate": f"{run}/{method}",
                        "reference": f"{ref_run}/{ref_method}",
                        **paired_report(values, grouped[key], args.bootstrap, rng, tiles),
                    })
    seed_groups = defaultdict(list)
    for comparison in comparisons:
        if comparison["run"].startswith("adapted"):
            family = comparison["run"].split("_seed", 1)[0]
            key = (comparison["group"], family, comparison["cost"], comparison["control"])
            seed_groups[key].append(comparison)
    across_seeds = []
    for (group, family, cost, control), runs in sorted(seed_groups.items()):
        effects = [r["reference_minus_candidate"]["cvar95"] for r in runs]
        across_seeds.append({
            "group": group, "family": family, "cost": cost, "control": control, "seeds": len(effects),
            "cvar95_deltas_by_run": dict(zip((r["run"] for r in runs), effects)),
            "mean_delta": float(np.mean(effects)),
            "sample_sd": float(np.std(effects, ddof=1)) if len(effects) > 1 else None,
        })
    return {"summary": summaries, "paired_signedness": comparisons,
            "other_paired_comparisons": other_comparisons, "across_seeds": across_seeds}


def read_reusable_rows(directory, manifest, scenes_by_id, methods_by_run):
    """Read completed arms only when scene, checkpoint and solver settings match."""
    old = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    comparable = (
        "split", "index_sha256", "patches", "limit", "snaphu", "device",
        "batch_size", "cost_scale", "eps", "clip", "water_policy",
    )
    mismatched = [key for key in comparable if old[key] != manifest[key]]
    if old.get("edge_target", "released") != manifest.get("edge_target", "released"):
        mismatched.append("edge_target")
    if old.get("complete") is not True or mismatched:
        raise ValueError(f"Cannot reuse incomplete or incompatible run {directory}: {mismatched}")
    matching_runs = {
        run for run, entry in manifest["checkpoints"].items()
        if old["checkpoints"].get(run, {}).get("sha256") == entry["sha256"]
    }
    grouped = defaultdict(dict)
    with (directory / "per_scene.csv").open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if set(reader.fieldnames or ()) != set(CSV_FIELDS):
            raise ValueError("Cannot reuse an evaluation with a different per-scene schema")
        for row in reader:
            run, method, scene_id = row["run"], row["method"], row["scene"]
            if run != "baseline" and run not in matching_runs:
                continue
            if method not in methods_by_run.get(run, ()):
                continue
            entries = grouped[run, method]
            scene = scenes_by_id.get(scene_id)
            if scene_id in entries or scene is None or any(
                row[key] != scene[key] for key in ("sensor", "difficulty")
            ):
                raise ValueError(f"Incompatible cached row for {run}/{method}/{scene_id}")
            for key in ("runtime_s", "model_s", "rmse", "mae", "slip", "eps", "congruence"):
                row[key] = None if key == "congruence" and row[key] == "" else float(row[key])
            for key in ("residues", *EDGE_COUNTS):
                row[key] = int(row[key])
            entries[scene_id] = row
    if not grouped or any(rows.keys() != scenes_by_id.keys() for rows in grouped.values()):
        raise ValueError(f"Reusable evaluation has missing scenes or no compatible arms: {directory}")
    return grouped


def evaluate(args):
    device = torch.device(args.device)
    index_hash = sha256(args.data / "index.jsonl")
    source_hash = sha256(args.source)
    if args.source_sha256 and source_hash != args.source_sha256.lower():
        raise ValueError("Source checkpoint hash differs from the requested checkpoint")
    source = load_checkpoint(args.source)
    if int(source["config"]["model"]["decoder"]["out_channels"]) != 6 or "lbdlpu_training" in source:
        raise ValueError("The zero-shot model must be the original three-class C-band checkpoint")
    input_grad = bool(source["config"]["data"]["input_grad"])
    batches = loader(args, "test", input_grad)
    tiles = None
    if args.tile_map:
        with args.tile_map.open(newline="", encoding="utf-8-sig") as stream:
            records = list(csv.DictReader(stream))
        tiles = {r["scene"]: r["tile"] for r in records}
        if len(tiles) != len(records) or any(not v.strip() for v in tiles.values()):
            raise ValueError("Tile map requires unique scene IDs and nonempty tile IDs")
        if not {r["id"] for r in batches.dataset.rows}.issubset(tiles):
            raise ValueError("Tile map is missing test scene IDs")
    calibration = None
    if args.snaphu_calibration:
        calibration = json.loads(args.snaphu_calibration.read_text(encoding="utf-8"))
        if (calibration["split"] != "val" or calibration["index_sha256"] != index_hash
                or (args.limit is None and
                    (calibration["limit"] is not None or calibration["selected"]["n"] != 1000))):
            raise ValueError("SNAPHU calibration is incompatible with this test protocol")
    checkpoints = {"source3": {"path": str(args.source), "sha256": source_hash}}
    for path in args.adapted:
        saved = load_checkpoint(path)
        info = saved["lbdlpu_training"]
        if (info["source_sha256"] != source_hash or info["index_sha256"] != index_hash
                or (args.limit is None and info["limit"] is not None)
                or info.get("edge_target", "released") != args.edge_target
                or bool(saved["config"]["data"]["input_grad"]) != input_grad
                or int(saved["config"]["model"]["decoder"]["out_channels"]) != 2 * info["classes"]):
            raise ValueError(f"Adapted checkpoint is incompatible with this test protocol: {path}")
        name = f"adapted{info['classes']}_seed{info['seed']}"
        if name in checkpoints:
            raise ValueError(f"Duplicate adapted checkpoint {name}")
        checkpoints[name] = {"path": str(path), "sha256": sha256(path), "training": info}
    manifest = {
        "split": "test", "index_sha256": index_hash, "patches": len(batches.dataset),
        "limit": args.limit, "checkpoints": checkpoints, "snaphu": calibration, "edge_target": args.edge_target,
        "device": str(device), "batch_size": args.batch_size,
        "tile_map_sha256": sha256(args.tile_map) if args.tile_map else None,
        "cost_scale": args.cost_scale, "eps": 1e-3, "clip": 8,
        "bootstrap_draws": args.bootstrap, "bootstrap_seed": args.seed,
        "cvar95": "mean of the largest ceil(n/20) aligned scene RMSEs",
        "water_policy": "full-grid solving, valid-only evaluation and edge supervision",
        "complete": False,
    }
    methods_by_run = {"baseline": ["unit_mcf"] + (["snaphu"] if calibration else [])}
    for name, checkpoint in checkpoints.items():
        methods_by_run[name] = list(METHOD_NAMES)
        if checkpoint.get("training", {}).get("classes") == 5:
            methods_by_run[name].extend(method + "_linear" for method in METHOD_NAMES)
    reused = {}
    if args.reuse_evaluation:
        scenes_by_id = {row["id"]: row for row in batches.dataset.rows}
        reused = read_reusable_rows(args.reuse_evaluation, manifest, scenes_by_id, methods_by_run)
        manifest["reused_evaluation"] = {
            "directory": str(args.reuse_evaluation),
            "rows_sha256": sha256(args.reuse_evaluation / "per_scene.csv"),
            "methods": [f"{run}/{method}" for run, method in sorted(reused)],
        }
    if calibration and ("baseline", "snaphu") not in reused and not baselines.snaphu_available():
        raise RuntimeError("SNAPHU package is unavailable")
    new_directory(args.out)
    write_json(args.out / "manifest.json", manifest)
    rows = [row for arm in reused.values() for row in arm.values()]
    with (args.out / "per_scene.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

        def record(run, method, scene, prediction, seconds, model_seconds=0.0):
            row = {key: scene[key] for key in ("scene", "sensor", "difficulty")}
            row.update(run=run, method=method, runtime_s=seconds, model_s=model_seconds,
                       **lbdlpu.score(prediction, scene))
            writer.writerow(row)
            rows.append(row)

        for name, checkpoint in checkpoints.items():
            pending = {method for method in methods_by_run[name] if (name, method) not in reused}
            baseline_pending = {
                method for method in methods_by_run["baseline"] if ("baseline", method) not in reused
            } if name == "source3" else set()
            if not pending and not baseline_pending:
                continue
            saved = source if name == "source3" else load_checkpoint(checkpoint["path"])
            model, _, _ = model_from_checkpoint(saved, device)
            del saved
            model.eval()
            with torch.inference_mode():
                for batch in tqdm(batches, desc=name):
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    start = time.perf_counter()
                    logits, _ = model.encode({"input": batch["input"].to(device)})
                    prob = logits.reshape(len(logits), 2, -1, *logits.shape[-2:]).double()
                    probs = prob.softmax(dim=2).cpu().numpy()
                    model_seconds = (time.perf_counter() - start) / len(probs)
                    for scene, edge_prob in zip(scenes(batch), probs):
                        psi = scene["psi"]
                        if "unit_mcf" in baseline_pending:
                            start = time.perf_counter()
                            pred = mcf.unwrap_mcf(psi, backend="ortools")
                            record("baseline", "unit_mcf", scene, pred, time.perf_counter() - start)
                        if "snaphu" in baseline_pending:
                            start = time.perf_counter()
                            pred = snaphu(scene, calibration["selected"])
                            record("baseline", "snaphu", scene, pred, time.perf_counter() - start)
                        signed_costs = None
                        for method in METHOD_NAMES:
                            linear = method + "_linear"
                            if method not in pending and linear not in pending:
                                continue
                            start = time.perf_counter()
                            if method == "neutral":
                                first, second = lbdlpu.marginal_costs(lbdlpu.sign_neutral(edge_prob))
                            else:
                                if signed_costs is None:
                                    signed_costs = lbdlpu.marginal_costs(edge_prob)
                                first, second = signed_costs
                                if method == "neutral_cost":
                                    first = lbdlpu.average_directional_costs(first)
                                    if second is not None:
                                        second = lbdlpu.average_directional_costs(second)
                            if method in pending:
                                pred = lbdlpu.solve(psi, first, second, cost_scale=args.cost_scale)
                                record(name, method, scene, pred, time.perf_counter() - start, model_seconds)
                            if linear in pending:
                                start = time.perf_counter()
                                pred = lbdlpu.solve(psi, first, cost_scale=args.cost_scale)
                                record(name, linear, scene, pred,
                                       time.perf_counter() - start, model_seconds)
                    stream.flush()
            del model
    results = report(rows, args, tiles)
    write_json(args.out / "report.json", results)
    manifest["complete"] = True
    write_json(args.out / "manifest.json", manifest)


def compare_targets(args):
    """Compare matched three-class phase results under the two target definitions."""
    seeds = args.training_seeds
    if len(set(seeds)) != len(seeds):
        raise ValueError("Training seeds must be unique")
    if args.out.exists():
        raise FileExistsError(args.out)
    directories = (args.released, args.corrected)
    manifests = [json.loads((p / "manifest.json").read_text(encoding="utf-8")) for p in directories]
    targets = [m.get("edge_target", "released") for m in manifests]
    if targets != list(lbdlpu.EDGE_TARGETS) or any(
        not m["complete"] or m["split"] != "test" or m["limit"] is not None or m["patches"] != 1000
        for m in manifests
    ):
        raise ValueError("Use completed released and observed-congruent full held-out evaluations")
    old, new = manifests
    comparable = ("index_sha256", "device", "batch_size", "snaphu", "cost_scale", "eps", "clip", "water_policy")
    differences = [field for field in comparable if old[field] != new[field]]
    if old["checkpoints"]["source3"]["sha256"] != new["checkpoints"]["source3"]["sha256"]:
        differences.append("source checkpoint")
    if differences:
        raise ValueError(f"The held-out evaluations are not comparable: {differences}")

    runs = {f"adapted3_seed{seed}": seed for seed in seeds}
    training = {}
    for run, seed in runs.items():
        if any(run not in m["checkpoints"] for m in manifests):
            raise ValueError(f"Both evaluations must include the three-class checkpoint for seed {seed}")
        protocols = [m["checkpoints"][run]["training"] for m in manifests]
        comparable_protocols = [{k: v for k, v in protocol.items() if k != "edge_target"}
                                for protocol in protocols]
        if (comparable_protocols[0] != comparable_protocols[1]
                or any(p["seed"] != seed or p["classes"] != 3 for p in protocols)
                or [p.get("edge_target", "released") for p in protocols] != targets):
            raise ValueError(f"The held-out evaluations have incompatible training protocols for seed {seed}")
        training[run] = comparable_protocols[0]

    arms = []
    for directory in directories:
        grouped = {run: {method: {} for method in METHOD_NAMES} for run in runs}
        with (directory / "per_scene.csv").open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                if row["run"] not in grouped or row["method"] not in METHOD_NAMES:
                    continue
                by_scene = grouped[row["run"]][row["method"]]
                if row["scene"] in by_scene:
                    raise ValueError(f"Duplicate scene in {directory}: {row['scene']}")
                by_scene[row["scene"]] = dict(row, rmse=float(row["rmse"]), slip=float(row["slip"]))
        arms.append(grouped)
    scenes = arms[0][next(iter(runs))]["signed"]
    strata = {sid: (r["sensor"], r["difficulty"]) for sid, r in scenes.items()}
    if len(strata) != 1000 or any(
        {sid: (r["sensor"], r["difficulty"]) for sid, r in rows.items()} != strata
        for group in arms for methods in group.values() for rows in methods.values()
    ):
        raise ValueError("The two evaluations must contain the same 1,000 scenes and strata for all three controls")

    scopes = {"all": sorted(scenes)}
    for sid, (sensor, difficulty) in sorted(strata.items()):
        for scope in (f"sensor/{sensor}", f"difficulty/{difficulty}", f"{sensor}/{difficulty}"):
            scopes.setdefault(scope, []).append(sid)
    reports = {}
    for run, seed in runs.items():
        reports[str(seed)] = {
            "checkpoints": {target: m["checkpoints"][run]["sha256"] for target, m in zip(targets, manifests)},
            "training": training[run],
            "phase_comparisons": compare_target_phases(
                [group[run] for group in arms], targets, scopes, args.bootstrap, args.seed
            ),
        }
    results = reports[str(seeds[0])] if len(seeds) == 1 else {"by_seed": reports}
    write_json(args.out, {
        **results, "index_sha256": old["index_sha256"],
        "effect": "released-target error minus observed-congruent-target error for the same cost mode",
        "signedness_gain_change": "corrected neutral-minus-signed benefit minus released neutral-minus-signed benefit",
    })


def compare_target_phases(arms, targets, scopes, bootstrap, seed):
    result = {}
    rng = np.random.default_rng(seed)
    for scope, ids in scopes.items():
        comparisons = {}
        for method in METHOD_NAMES:
            reference, candidate = ([group[method][sid] for sid in ids] for group in arms)
            comparison = paired_report(candidate, reference, bootstrap, rng, tiles=None)
            for target, rows in zip(targets, (reference, candidate)):
                comparison[target] = dict(zip(PHASE_METRICS, phase_summary([r["rmse"] for r in rows]).tolist()))
                comparison[target]["mean_slip"] = float(np.mean([r["slip"] for r in rows]))
                comparison[target]["cat_slip_005"] = float(np.mean([r["slip"] >= .05 for r in rows]))
            comparison["reference_minus_candidate"]["mean_slip"] = (
                comparison[targets[0]]["mean_slip"] - comparison[targets[1]]["mean_slip"]
            )
            comparisons[method] = comparison
        signed = comparisons["signed"]["reference_minus_candidate"]
        neutral = comparisons["neutral_cost"]["reference_minus_candidate"]
        result[scope] = {"methods": comparisons, "signedness_gain_change": {
            metric: signed[metric] - neutral[metric] for metric in signed
        }}
    return result


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    compare = subcommands.add_parser("compare-targets", help="pair held-out evaluations by training seed")
    compare.set_defaults(function=compare_targets)
    compare.add_argument("--released", type=Path, required=True)
    compare.add_argument("--corrected", type=Path, required=True)
    compare.add_argument("--out", type=Path, required=True, help="new JSON file")
    compare.add_argument("--training-seeds", nargs="+", type=int, default=[42])
    compare.add_argument("--bootstrap", type=int, default=2000)
    compare.add_argument("--seed", type=int, default=42)
    for name, function in (("calibrate", calibrate), ("train", fit), ("evaluate", evaluate)):
        sub = subcommands.add_parser(name)
        sub.set_defaults(function=function)
        sub.add_argument("--data", type=Path, required=True, help="release root containing index.jsonl and sim/")
        sub.add_argument("--out", type=Path, required=True, help="new output directory")
        sub.add_argument("--batch-size", type=positive_int, default=4)
        sub.add_argument("--workers", type=int, default=0)
        sub.add_argument("--limit", type=positive_int, help="first N patches per split for smoke tests only")
        sub.add_argument("--seed", type=int, default=42)
        if name != "calibrate":
            sub.add_argument("--device", default="cuda")
            sub.add_argument("--source", type=Path, required=True)
            sub.add_argument("--edge-target", choices=lbdlpu.EDGE_TARGETS, default="released",
                             help="released labels or the nearest observation-congruent lift of clean phase")
        if name == "train":
            sub.add_argument("--classes", type=int, choices=(3, 5), required=True)
            sub.add_argument("--epochs", type=positive_int, default=25)
            sub.add_argument("--lr", type=float, default=2e-5)
            sub.add_argument("--amp", action="store_true")
        if name == "evaluate":
            sub.add_argument("--source-sha256", help="expected SHA-256 of the original C-band checkpoint")
            sub.add_argument("--adapted", type=Path, nargs="*", default=[])
            sub.add_argument("--snaphu-calibration", type=Path)
            sub.add_argument("--reuse-evaluation", type=Path,
                             help="completed evaluation directory whose compatible arms can be reused")
            sub.add_argument("--tile-map", type=Path, help="CSV with scene,tile and zero-padded scene IDs")
            sub.add_argument("--cost-scale", type=positive_int, default=1000)
            sub.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    if getattr(args, "workers", 0) < 0 or getattr(args, "bootstrap", 0) < 0:
        parser.error("workers and bootstrap draws must be nonnegative")
    if hasattr(args, "lr") and (not math.isfinite(args.lr) or args.lr <= 0):
        parser.error("learning rate must be finite and positive")
    args.function(args)


if __name__ == "__main__":
    main()
