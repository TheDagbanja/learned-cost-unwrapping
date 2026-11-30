"""Score Ridgecrest sensitivity solves on one frozen region and datum support."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.transform import rowcol
from rasterio.warp import transform, transform_geom
from scipy.ndimage import distance_transform_edt

from scripts.gps_validate import LAMBDA_C_BAND
from scripts.run_sentinel1_snaphu import product_file, read_exact_window


def indices(grid, lon, lat):
    x, y = transform("EPSG:4326", grid.crs, list(lon), list(lat))
    return tuple(np.asarray(index) for index in rowcol(grid.transform, x, y))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--ucsd-archive", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=Path("results/sentinel1_snaphu_jag/ridgecrest"))
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="score finished cases while the remaining solves are running")
    args = parser.parse_args()

    config = json.loads(Path("configs/sentinel1_snaphu_validation.json").read_text(encoding="utf-8"))
    event = next(item for item in config["events"] if item["id"] == "ridgecrest")
    area = json.loads((args.baseline / "learned_minus_snaphu_land_regions.geojson").read_text(encoding="utf-8"))
    region_geometry = max(area["features"], key=lambda item: item["properties"]["area_km2"])["geometry"]
    with (args.baseline / "gnss_stations.csv").open(newline="", encoding="utf-8") as stream:
        cohort = list(csv.DictReader(stream))
    with Path(event["stations"]).open(newline="", encoding="utf-8-sig") as stream:
        probe = next(row for row in csv.DictReader(stream) if row["station"] == "P595")
    with ZipFile(args.ucsd_archive) as archive, archive.open("S1_los_T071.lltnde") as stream:
        ucsd = np.loadtxt(stream, usecols=(0, 1, 6))

    with rasterio.open(args.baseline / "learned_minus_snaphu_cycles.tif") as grid:
        codes = grid.read(1, masked=True)
        comparable = ~np.ma.getmaskarray(codes)
        learned, _ = read_exact_window(Path(event["learned"]), grid)
        coherence, _ = read_exact_window(product_file(event["product"], "corr"), grid)
        region = geometry_mask([transform_geom("EPSG:4326", grid.crs, region_geometry)],
                               out_shape=grid.shape, transform=grid.transform, invert=True)
        from_boundary = distance_transform_edt(region, sampling=grid.res)
        to_region = distance_transform_edt(~region, sampling=grid.res)
        to_disagreement = distance_transform_edt(codes.filled(0) == 0, sampling=grid.res)
        control = comparable & (coherence >= 0.5) & (to_region < 20000) & (to_disagreement >= 1000)
        interior = comparable & region & (coherence >= 0.5) & (from_boundary >= 500)

        rows, cols = indices(grid, ucsd[:, 0], ucsd[:, 1])
        inside = (rows >= 0) & (rows < grid.height) & (cols >= 0) & (cols < grid.width)
        los_index = rows[inside], cols[inside]
        ucsd_los_cm = ucsd[inside, 2] / 10
        station_index = indices(grid, (float(row["lon"]) for row in cohort),
                                (float(row["lat"]) for row in cohort))
        pr, pc = indices(grid, [float(probe["lon"])], [float(probe["lat"])])
        probe_index = int(pr[0]), int(pc[0])
        gps = np.asarray([float(row["gps_phase_rad"]) for row in cohort])
        cm_per_rad = LAMBDA_C_BAND * 100 / (4 * np.pi)
        outputs = []

        manifests = sorted(args.runs.glob("*/manifest.json"))
        originals = {f"original_{mode}_L{looks}" for mode in ("smooth", "defo") for looks in (1, 4, 8, 16)}
        cases = {manifest.parent.name for manifest in manifests}
        complete = originals <= cases and any(case.startswith("expanded") for case in cases)
        if not manifests or (not complete and not args.allow_incomplete):
            raise ValueError("Expected all original-window cases and at least one completed expanded solve")
        for manifest in manifests:
            name = manifest.parent.name
            metadata = json.loads(manifest.read_text(encoding="utf-8"))
            candidate, _ = read_exact_window(manifest.parent / "snaphu_phase.tif", grid)
            components, _ = read_exact_window(manifest.parent / "snaphu_components.tif", grid)
            station_components = components[station_index]
            positive = station_components[np.isfinite(station_components) & (station_components > 0)]
            labels, counts = np.unique(positive, return_counts=True)
            main = components == labels[np.argmax(counts)] if counts.size else np.zeros(grid.shape, dtype=bool)
            datum_stations = main[station_index]
            anchor = control & main
            delta = learned - candidate
            can_align = anchor.sum() >= 9
            cycle_difference = np.rint((delta - np.median(delta[anchor])) / (2 * np.pi)) if can_align else None
            matched_region = region & main
            los_control = anchor[los_index]
            los_region = interior[los_index] & main[los_index]
            residual = -candidate[los_index] * cm_per_rad - ucsd_los_cm
            if los_control.any():
                residual -= np.median(residual[los_control])
            probe_gps_residual = None
            if main[probe_index] and datum_stations.any():
                station_datum = np.mean((candidate[station_index] - gps)[datum_stations])
                probe_gps_residual = (candidate[probe_index] - float(probe["gps_phase"]) - station_datum) * cm_per_rad
            fraction = float(np.mean(cycle_difference[matched_region] != 0)) if can_align and matched_region.any() else None
            outputs.append({
                "case": name, "cost": metadata["settings"]["cost"], "nlooks": metadata["settings"]["nlooks"],
                "padding_pixels": metadata["window_padding_pixels"],
                "solve_rows": metadata["shape"][0], "solve_columns": metadata["shape"][1],
                "runtime_s": metadata["solver_seconds"], "positive_component_pixels": metadata["positive_component_pixels"],
                "region_support": int(matched_region.sum()),
                "region_total": int(region.sum()), "region_disagreement_fraction": fraction,
                "p595_cycles_learned_minus_snaphu": int(cycle_difference[probe_index]) if can_align and main[probe_index] else None,
                "p595_abs_gnss_residual_cm": abs(float(probe_gps_residual)) if probe_gps_residual is not None else None,
                "datum_gnss_count": int(datum_stations.sum()), "ucsd_region_count": int(los_region.sum()),
                "ucsd_region_median_absolute_cm": float(np.median(np.abs(residual[los_region]))) if los_control.any() and los_region.any() else None,
            })

    with (args.runs / "sensitivity.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(outputs[0]))
        writer.writeheader()
        writer.writerows(outputs)


if __name__ == "__main__":
    main()
