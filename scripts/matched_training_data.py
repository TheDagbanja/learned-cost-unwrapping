"""Generate paired wavelength training fields without touching the test stream."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from scripts.run_transfer_diagnostics import REGIMES, TILE, UAVSAR_WAVELENGTH, factorial_scenes
from src import lbdlpu, utils


BANDS = ("C", "L")
# The published factorial already reserves stream 1 for test and stream 2 for calibration.
TRAIN_STREAM = 3
TEST_STREAM = 1


class MatchedTrainingDataset(Dataset):
    def __init__(self, root, band, include_grad):
        self.root = root
        self.band = band
        self.include_grad = include_grad
        self.manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest["train_stream"] != TRAIN_STREAM or self.manifest["test_stream"] != TEST_STREAM:
            raise ValueError("Unexpected matched-training field streams")
        self.psi = self.kx = self.ky = None

    def __len__(self):
        return self.manifest["base_fields"] * len(REGIMES)

    def __getitem__(self, index):
        if self.psi is None:
            self.psi, self.kx, self.ky = (
                np.load(self.root / f"{self.band}_{name}.npy", mmap_mode="r")
                for name in ("wrapped", "kx", "ky")
            )
        psi = torch.from_numpy(self.psi[index].copy())
        return {"input": utils.encode_input(psi, include_grad=self.include_grad),
                "k_x": torch.from_numpy(self.kx[index].copy()),
                "k_y": torch.from_numpy(self.ky[index].copy())}


def prepare(root: Path, fields: int):
    root.mkdir(parents=True, exist_ok=False)
    count = fields * len(REGIMES)
    shapes = {"wrapped": (count, TILE, TILE), "kx": (count, TILE, TILE - 1), "ky": (count, TILE - 1, TILE)}
    arrays = {
        (band, key): np.lib.format.open_memmap(root / f"{band}_{key}.npy", mode="w+",
                                             shape=shape, dtype=np.float32 if key == "wrapped" else np.int8)
        for band in BANDS for key, shape in shapes.items()
    }
    written = {band: 0 for band in BANDS}
    for scene, psi, phi, _, _ in factorial_scenes(fields, TRAIN_STREAM, UAVSAR_WAVELENGTH):
        band = scene["band"]
        slot = written[band]
        kx, ky = lbdlpu.observed_ambiguities(psi, phi)
        arrays[band, "wrapped"][slot] = psi
        arrays[band, "kx"][slot] = np.clip(kx, -1, 1) + 1
        arrays[band, "ky"][slot] = np.clip(ky, -1, 1) + 1
        written[band] += 1
        if band == BANDS[-1] and slot % 500 == 0:
            print(f"Rendered {slot + 1}/{count} paired training observations per band", flush=True)
    if any(value != count for value in written.values()):
        raise ValueError("Incomplete matched training dataset")
    for array in arrays.values():
        array.flush()
    manifest = {"base_fields": fields, "observations_per_band": count, "train_stream": TRAIN_STREAM,
                "test_stream": TEST_STREAM, "regimes": list(REGIMES), "l_wavelength_m": UAVSAR_WAVELENGTH,
                "edge_target": "observed-congruent, clipped to three classes"}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fields", type=int, default=3000)
    args = parser.parse_args()
    if args.fields < 1:
        parser.error("fields must be positive")
    prepare(args.out, args.fields)


if __name__ == "__main__":
    main()
