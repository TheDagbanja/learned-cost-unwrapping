"""Solve the frozen Ridgecrest footprint and statistical-cost comparison grid."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from scripts.run_sentinel1_snaphu import solve_event


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new results directory")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--group", choices=("all", "smooth", "defo", "footprint"), default="all",
                        help="run the full grid, one cost mode, or only the expanded case")
    parser.add_argument("--padding", type=int, default=128,
                        help="extra pixels on each edge of the expanded smooth-mode case")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.padding < 1:
        parser.error("--padding must be positive")

    config = json.loads(Path("configs/sentinel1_snaphu_validation.json").read_text(encoding="utf-8"))
    event = next(item for item in config["events"] if item["id"] == "ridgecrest")
    cases = []
    if args.group in ("all", "smooth", "footprint"):
        cases.append(("expanded_smooth_L16", "smooth", 16, args.padding))
    cases.extend((f"original_{mode}_L{looks}", mode, looks, 0)
                 for mode in ("smooth", "defo") if args.group in ("all", mode)
                 for looks in (1, 4, 8, 16))

    args.out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = {
            pool.submit(solve_event, {**event, "id": name, "window_padding_pixels": padding},
                        {"cost": mode, "nlooks": float(looks), "init": "mcf"}, args.out): name
            for name, mode, looks, padding in cases
        }
        for future in as_completed(futures):
            print(future.result(), flush=True)


if __name__ == "__main__":
    main()
