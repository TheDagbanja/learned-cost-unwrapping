"""Train and score independent C-band seeds or a matched wavelength checkpoint."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from ext_dl.denet import DENetBaseline, denet_edge_costs, denet_loss
from scripts.lbdlpu_experiment import load_checkpoint, model_from_checkpoint, sha256, write_json
from scripts.matched_training_data import MatchedTrainingDataset, TEST_STREAM
from scripts.run_transfer_diagnostics import UAVSAR_WAVELENGTH, factorial_scenes, simulation_score
from src import lbdlpu, mcf, metrics, utils
from src.dataset import InSARDLPUDataset
from src.models.unwrapper import PhaseUnwrapper


METHODS = ("signed", "unsigned", "denet")


def edge_loss(logits, batch, classes):
    """The signed and magnitude-only heads use the same focal loss and edge support."""
    height, width = logits.shape[-2:]
    predictions = logits.float().view(-1, 2, classes, height, width)
    losses = []
    for key, values in (("k_x", predictions[:, 0, :, :, :-1]), ("k_y", predictions[:, 1, :, :-1, :])):
        target = batch[key][:, :values.shape[-2], :values.shape[-1]].long()
        nonzero = target.ne(1)
        if classes == 2:
            target = nonzero.long()
        logp = values.log_softmax(dim=1).gather(1, target.unsqueeze(1)).squeeze(1)
        weights = 1 + 7 * nonzero
        losses.append((-weights * (1 - logp.exp()).square() * logp).flatten())
    return torch.cat(losses).mean()


def make_model(args, saved, device):
    if args.study == "factorial":
        model, _, include_grad = model_from_checkpoint(saved, device)
    elif args.method == "denet":
        return DENetBaseline().to(device), True
    else:
        config = OmegaConf.create(saved["config"]["model"])
        config.decoder.out_channels = 6 if args.method == "signed" else 4
        include_grad = bool(saved["config"]["data"]["input_grad"])
        model = PhaseUnwrapper(config, img_size=256).to(device)
    model.set_adaptation_mode("pretrain")
    return model, include_grad


def train_dataset(args, include_grad):
    if args.study == "factorial":
        return MatchedTrainingDataset(args.data, args.train_band, include_grad)
    return InSARDLPUDataset(str(args.data), split="train", input_grad=include_grad, limit=args.limit)


def train(args, model, data, protocol, device):
    generator = torch.Generator()
    loader = DataLoader(data, batch_size=args.batch, shuffle=True, generator=generator,
                        num_workers=args.workers, persistent_workers=args.workers > 0,
                        pin_memory=device.type == "cuda", drop_last=True)
    if not len(loader):
        raise ValueError("Training requires at least one complete batch")
    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.05)

    def schedule(step):
        if step < len(loader):
            return (step + 1) / len(loader)
        fraction = (step - len(loader)) / max(1, (args.epochs - 1) * len(loader))
        return .5 * (1 + math.cos(math.pi * min(1., fraction)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    path = args.out / "state.pt"
    history = []
    if path.is_file():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["protocol"] != protocol:
            raise ValueError("Checkpoint protocol differs from the requested run")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        history = state["history"]
    classes = 3 if args.method == "signed" else 2
    for epoch in range(len(history) + 1, args.epochs + 1):
        utils.set_seed(args.seed + epoch)
        generator.manual_seed(args.seed + epoch)
        model.train()
        running = 0.0
        started = time.perf_counter()
        for step, batch in enumerate(loader, 1):
            batch = utils.move_batch_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp):
                if args.method == "denet":
                    loss = denet_loss(model(batch), batch)["total"]
                else:
                    loss = edge_loss(model.encode(batch)[0], batch, classes)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch}, batch {step}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale:
                scheduler.step()
            running += float(loss.detach())
            if step == 1 or step % 100 == 0:
                print(f"epoch {epoch}/{args.epochs} batch {step}/{len(loader)} loss {running/step:.5f} "
                      f"elapsed {time.perf_counter()-started:.0f}s", flush=True)
        history.append({"epoch": epoch, "loss": running / len(loader), "seconds": time.perf_counter() - started})
        temporary = path.with_suffix(".partial")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                    "history": history, "protocol": protocol}, temporary)
        temporary.replace(path)
        write_json(args.out / "history.json", history)


def symmetric_costs(probability):
    # Two equally probable signs for each predicted nonzero ambiguity.
    cost = np.clip(-np.log(probability / 2 + 1e-3), 0, 8)
    wx, wy = cost[0, :, :-1], cost[1, :-1, :]
    return wx, wx, wy, wy


def score_scene(args, method, probability, psi, phi, info):
    if method == "denet":
        wx, wy = denet_edge_costs(probability)
        costs = {"denet": (wx, wx, wy, wy)}
    elif method == "unsigned":
        costs = {"trained_unsigned": symmetric_costs(probability[:, 1])}
    else:
        signed, _ = lbdlpu.marginal_costs(probability)
        costs = {"signed": signed, "cost_averaged": lbdlpu.average_directional_costs(signed)}
        if args.study == "cband":
            costs["probability_neutral"] = symmetric_costs(probability[:, 0] + probability[:, 2])
    for arm, costs_for_arm in costs.items():
        prediction = lbdlpu.solve(psi, costs_for_arm)
        if args.study == "cband":
            scores = metrics.decomposition_metrics(prediction, phi, psi)
        else:
            scores = simulation_score(prediction, phi, psi, np.ones(psi.shape, dtype=bool), info["wavelength_m"])
        yield dict(info, method=arm, seed=args.seed, **scores)


@torch.inference_mode()
def probabilities(model, method, batch, device):
    if method == "denet":
        return model({"wrapped": batch.to(device)})["p_disc"].cpu().numpy()
    logits, _ = model.encode({"input": batch.to(device)})
    classes = 3 if method == "signed" else 2
    return logits.reshape(len(logits), 2, classes, *logits.shape[-2:]).double().softmax(dim=2).cpu().numpy()


def evaluate(args, model, include_grad, device):
    model.eval()
    writing = args.out / "per_scene.partial"
    count = 0
    with writing.open("w", newline="", encoding="utf-8") as stream:
        writer = None

        def write_scene(probability, psi, phi, info):
            nonlocal writer, count
            for row in score_scene(args, args.method, probability, psi, phi, info):
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
            count += 1
            if count % 25 == 0:
                print(f"Scored {count} test observations", flush=True)

        if args.study == "cband":
            data = InSARDLPUDataset(str(args.data), split="test", input_grad=include_grad, limit=args.test_limit)
            for batch in DataLoader(data, batch_size=args.batch, num_workers=args.workers):
                inputs = batch["wrapped" if args.method == "denet" else "input"]
                probs = probabilities(model, args.method, inputs, device)
                for index, p in enumerate(probs):
                    write_scene(p, batch["wrapped"][index, 0].numpy(), batch["absolute"][index, 0].numpy(),
                                {"scene": batch["name"][index]})
        else:
            for info, psi, phi, _, _ in factorial_scenes(args.test_limit or 1000, TEST_STREAM, UAVSAR_WAVELENGTH):
                signal = utils.encode_input(torch.from_numpy(psi), include_grad=include_grad)
                p = probabilities(model, args.method, signal.unsqueeze(0), device)[0]
                write_scene(p, psi, phi, dict(info, train_band=args.train_band))
    writing.replace(args.out / "per_scene.csv")
    write_json(args.out / "completed.json", {"test_observations": count, "state_sha256": sha256(args.out / "state.pt")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("cband", "factorial"))
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--method", choices=METHODS, default="signed")
    parser.add_argument("--train-band", choices=("C", "L"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="training prefix for a C-band smoke test")
    parser.add_argument("--test-limit", type=int, help="test prefix for a smoke test")
    args = parser.parse_args()
    if args.study == "factorial" and (args.train_band is None or args.method != "signed" or args.limit is not None):
        parser.error("factorial uses a signed head, a specified train band, and all prepared training fields")
    if args.epochs < 1 or args.batch < 1 or args.workers < 0:
        parser.error("expected positive epochs and batch size, and nonnegative workers")
    args.lr = 2e-4 if args.study == "cband" else 2e-5
    args.out.mkdir(parents=True, exist_ok=True)
    utils.set_seed(args.seed)
    device = torch.device(args.device)
    saved = load_checkpoint(args.source)
    model, include_grad = make_model(args, saved, device)
    del saved
    data = train_dataset(args, include_grad)
    protocol = {"study": args.study, "method": args.method, "train_band": args.train_band,
                "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch, "lr": args.lr,
                "source_sha256": sha256(args.source), "training_observations": len(data),
                "test_limit": args.test_limit, "device_type": device.type,
                "dataset_root": str(args.data.resolve())}
    if isinstance(data, MatchedTrainingDataset):
        protocol["dataset"] = data.manifest
    protocol_path = args.out / "training_protocol.json"
    if protocol_path.is_file() and json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
        raise ValueError("Output directory belongs to a different training protocol")
    write_json(protocol_path, protocol)
    train(args, model, data, protocol, device)
    if not (args.out / "completed.json").is_file():
        evaluate(args, model, include_grad, device)


if __name__ == "__main__":
    main()
