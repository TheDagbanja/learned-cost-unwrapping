"""Run both JAG retraining studies on two available CUDA devices."""

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.summarize_signed_cost_retraining import BANDS, CBAND, SEEDS


def wait_for_gpu(device):
    command = ["nvidia-smi", "-i", device, "--query-compute-apps=pid", "--format=csv,noheader"]
    while subprocess.run(command, check=True, text=True, capture_output=True).stdout.strip():
        time.sleep(30)


def run_lane(args, device, jobs):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=device, HF_HUB_OFFLINE="1", OMP_NUM_THREADS="2",
               MKL_NUM_THREADS="2", PYTHONUNBUFFERED="1")
    for study, arm, seed in jobs:
        destination = args.out / study / f"{arm}_{seed}"
        if (destination / "completed.json").is_file():
            continue
        wait_for_gpu(device)
        destination.mkdir(parents=True, exist_ok=True)
        print(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} starting {study} {arm} seed {seed} on GPU {device}",
              flush=True)
        dataset = args.cband_data if study == "cband" else args.paired_data
        arm_option = "--method" if study == "cband" else "--train-band"
        command = [sys.executable, "-m", "scripts.run_signed_cost_retraining", study,
                   "--source", str(args.source), "--data", str(dataset), "--out", str(destination),
                   "--seed", str(seed), arm_option, arm, "--workers", str(args.workers)]
        with (destination / "run.log").open("ab") as stream:
            subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
        if not (destination / "completed.json").is_file():
            raise ValueError(f"Missing completion record for {destination}")


def run_study(args, study, arms):
    jobs = [(study, arm, seed) for seed in SEEDS for arm in arms]
    with ThreadPoolExecutor(max_workers=2) as executor:
        lanes = [executor.submit(run_lane, args, device, jobs[i::2]) for i, device in enumerate(args.gpus)]
        for lane in lanes:
            lane.result()
    subprocess.run([sys.executable, "-m", "scripts.summarize_signed_cost_retraining", str(args.out), study],
                   check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--cband-data", required=True, type=Path)
    parser.add_argument("--paired-data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--gpus", nargs=2, default=("0", "1"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if len(set(args.gpus)) != 2:
        parser.error("Select two distinct GPUs")
    if not args.source.is_file() or not args.cband_data.is_dir():
        parser.error("The source checkpoint and C-band dataset must exist")
    args.out.mkdir(parents=True, exist_ok=True)
    run_study(args, "cband", CBAND)
    if not (args.paired_data / "manifest.json").is_file():
        parser.error("The paired-field training data must be prepared before running the factorial")
    run_study(args, "factorial", BANDS)
