"""Run a separate SNAPHU baseline on each exact Sentinel-1 comparison window."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import rasterio
from rasterio.windows import Window


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def product_file(product, suffix):
    candidates = list(Path(product).glob(f"*_{suffix}.tif"))
    if len(candidates) != 1:
        raise ValueError(f"Expected one {suffix} raster in {product}, found {len(candidates)}")
    return candidates[0]


def resolve_raster(path):
    path = Path(path)
    if path.is_file():
        return path
    # Older Windows syncs placed their contents another level inside outputs.
    nested = path.parent / "outputs" / path.name
    if nested.is_file():
        return nested
    raise FileNotFoundError(path)


def read_exact_window(path, grid):
    """Read a pixel-aligned window of a source grid without resampling."""
    with rasterio.open(path) as source:
        if source.crs != grid.crs or not np.allclose(
            (source.transform.a, source.transform.b, source.transform.d, source.transform.e),
            (grid.transform.a, grid.transform.b, grid.transform.d, grid.transform.e),
            rtol=0, atol=1e-10,
        ):
            raise ValueError(f"Grid CRS or pixel dimensions differ for {path}")
        col, row = (~source.transform) * (grid.transform.c, grid.transform.f)
        if not np.allclose((col, row), (round(col), round(row)), rtol=0, atol=1e-7):
            raise ValueError(f"{path} is not aligned with the learned grid")
        col, row = round(col), round(row)
        if col < 0 or row < 0 or col + grid.width > source.width or row + grid.height > source.height:
            raise ValueError(f"The learned window is outside {path}")
        data = source.read(1, window=Window(col, row, grid.width, grid.height), masked=True)
    return np.ma.masked_invalid(data.astype(np.float64)).filled(np.nan), [row, col]


def write_raster(path, grid, data, nodata, *, description=None):
    with rasterio.open(
        path, "w", driver="GTiff", height=grid.height, width=grid.width, count=1,
        crs=grid.crs, transform=grid.transform, dtype=data.dtype, nodata=nodata,
        compress="deflate",
    ) as output:
        output.write(data, 1)
        if description:
            output.set_band_description(1, description)


def circular_residual(phase, reference):
    return np.angle(np.exp(1j * (phase - reference)))


def comparison_grid(learned, wrapped, padding):
    if padding < 0:
        raise ValueError("Window padding must be nonnegative")
    with rasterio.open(learned) as grid:
        if padding == 0:
            return SimpleNamespace(crs=grid.crs, transform=grid.transform,
                                   width=grid.width, height=grid.height)
        with rasterio.open(wrapped) as source:
            col, row = (~source.transform) * (grid.transform.c, grid.transform.f)
            if source.crs != grid.crs or not np.allclose(
                (source.transform.a, source.transform.b, source.transform.d, source.transform.e, col, row),
                (grid.transform.a, grid.transform.b, grid.transform.d, grid.transform.e, round(col), round(row)),
                rtol=0, atol=1e-7,
            ):
                raise ValueError("The original comparison window is not aligned with the wrapped phase grid")
            left, top = max(0, round(col) - padding), max(0, round(row) - padding)
            right = min(source.width, round(col) + grid.width + padding)
            bottom = min(source.height, round(row) + grid.height + padding)
            window = Window(left, top, right - left, bottom - top)
            return SimpleNamespace(crs=source.crs, transform=source.window_transform(window),
                                   width=int(window.width), height=int(window.height))


def solve_event(event, settings, root):
    import snaphu

    target = root / event["id"]
    target.mkdir(exist_ok=False)
    phase_path = product_file(event["product"], "wrapped_phase")
    corr_path = product_file(event["product"], "corr")
    learned_path = resolve_raster(event["learned"])
    padding = event.get("window_padding_pixels", 0)
    grid = comparison_grid(learned_path, phase_path, padding)
    wrapped, origin = read_exact_window(phase_path, grid)
    coherence, corr_origin = read_exact_window(corr_path, grid)
    if origin != corr_origin:
        raise ValueError(f"{event['id']}: wrapped phase and coherence use different windows")
    valid = np.isfinite(wrapped) & np.isfinite(coherence) & (coherence > 0)
    if not valid.any() or np.any(coherence[valid] > 1):
        raise ValueError(f"{event['id']}: empty support or invalid coherence")
    igram = np.exp(1j * np.where(valid, wrapped, 0)).astype(np.complex64)
    corr = np.where(valid, coherence, 0).astype(np.float32)
    began = time.perf_counter()
    phase, components = snaphu.unwrap(
        igram, corr, nlooks=settings["nlooks"], cost=settings["cost"],
        init=settings["init"], mask=valid,
    )
    runtime = time.perf_counter() - began
    residual = circular_residual(phase[valid], wrapped[valid])
    if not np.all(np.isfinite(residual)) or float(np.max(np.abs(residual))) > 1e-3:
        raise ValueError(f"{event['id']}: SNAPHU failed the wrapped-phase consistency check")
    write_raster(target / "snaphu_phase.tif", grid,
                 np.where(valid, phase, np.nan).astype(np.float32), np.nan,
                 description="SNAPHU unwrapped phase in radians")
    write_raster(target / "snaphu_components.tif", grid,
                 np.where(valid, components, 0).astype(np.uint32), 0,
                 description="SNAPHU connected-component labels")
    paths = {"wrapped": phase_path, "coherence": corr_path, "learned_roi": learned_path}
    manifest = {
        "event": event["id"],
        "implementation": f"snaphu-py {snaphu.__version__}",
        "settings": {**settings, "ntiles": [1, 1], "mask": "valid wrapped phase and positive valid coherence"},
        "inputs": {key: {"path": str(path), "sha256": sha256(path)} for key, path in paths.items()},
        "window_origin_row_col": origin,
        "window_padding_pixels": padding,
        "shape": list(wrapped.shape),
        "valid_pixels": int(valid.sum()),
        "positive_component_pixels": int((valid & (components > 0)).sum()),
        "max_wrapped_residual_rad": float(np.max(np.abs(residual))),
        "solver_seconds": runtime,
    }
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return f"{event['id']}: solved {wrapped.shape} with {valid.sum()} valid pixels in {runtime:.1f}s"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/sentinel1_snaphu_validation.json"))
    parser.add_argument("--out", type=Path, required=True, help="new results directory")
    parser.add_argument("--jobs", type=int, default=1, help="independent events solved in separate processes")
    args = parser.parse_args()
    if args.jobs <= 0:
        parser.error("--jobs must be positive")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    events = config["events"]
    settings = {key: config[key] for key in ("nlooks", "cost", "init")}
    if not events or len({event["id"] for event in events}) != len(events):
        raise ValueError("Expected distinct event IDs")
    args.out.mkdir(parents=True, exist_ok=False)
    if args.jobs == 1:
        for event in events:
            print(solve_event(event, settings, args.out), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            jobs = [pool.submit(solve_event, event, settings, args.out) for event in events]
            for job in jobs:
                print(job.result(), flush=True)


if __name__ == "__main__":
    main()
