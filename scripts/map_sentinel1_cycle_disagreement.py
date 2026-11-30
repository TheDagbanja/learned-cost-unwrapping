"""Score the fixed GNSS cohort and map relative integer-cycle differences."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import shapes
from rasterio.transform import rowcol
from rasterio.warp import transform, transform_geom
from scipy.ndimage import distance_transform_edt, find_objects, label

from scripts.gps_validate import LAMBDA_C_BAND
from scripts.run_sentinel1_snaphu import (
    circular_residual, product_file, read_exact_window, resolve_raster, sha256, write_raster,
)


NODATA = np.iinfo(np.int16).min
TWO_PI = 2 * np.pi
CM_PER_RAD = 100 * LAMBDA_C_BAND / (4 * np.pi)
HIGH_COHERENCE = 0.5
PHASE_TOLERANCE_RAD = 0.1
MIN_POLYGON_PIXELS = 9


def cycle_map(first, second, valid, coherence, components):
    """Assign a relative gauge within each component using its modal integer branch."""
    cycles = np.full(first.shape, NODATA, dtype=np.int16)
    offsets = []
    for component, extent in enumerate(find_objects(components), start=1):
        if extent is None:
            continue
        support = valid[extent] & (components[extent] == component)
        if support.sum() < MIN_POLYGON_PIXELS:
            continue
        difference = first[extent][support] - second[extent][support]
        high_coh = coherence[extent][support] >= HIGH_COHERENCE
        anchor = high_coh if high_coh.sum() >= MIN_POLYGON_PIXELS else np.ones(support.sum(), dtype=bool)
        fractional_offset = float(np.angle(np.exp(1j * difference[anchor]).mean()))
        error = np.abs(circular_residual(difference, fractional_offset))
        congruent = error <= PHASE_TOLERANCE_RAD
        anchor &= congruent
        if anchor.sum() < MIN_POLYGON_PIXELS:
            continue
        integers = np.rint((difference - fractional_offset) / TWO_PI).astype(np.int64)
        values, count = np.unique(integers[anchor], return_counts=True)
        mode = int(values[np.argmax(count)])
        relative = integers[congruent] - mode
        if relative.size and (relative.min() <= NODATA or relative.max() > np.iinfo(np.int16).max):
            raise ValueError("Cycle difference exceeds the int16 raster range")
        signed = np.full(integers.shape, NODATA, dtype=np.int16)
        signed[congruent] = relative
        cycles[extent][support] = signed
        offsets.append({
            "component": component, "support_pixels": int(support.sum()), "anchor_pixels": int(anchor.sum()),
            "excluded_noncongruent": int((~congruent).sum()),
            "fractional_datum_rad": fractional_offset, "modal_integer_offset": mode,
        })
    return cycles, offsets


def polygon_area(geometry):
    def ring_area(ring):
        xy = np.asarray(ring, dtype=np.float64)
        xy -= xy[0].copy()
        return abs(np.dot(xy[:-1, 0], xy[1:, 1]) - np.dot(xy[:-1, 1], xy[1:, 0])) / 2

    exterior, *interiors = geometry["coordinates"]
    return ring_area(exterior) - sum(ring_area(ring) for ring in interiors)


def write_regions(path, cycles, components, grid):
    """Export edge-connected areas of the same signed cycle difference to WGS84."""
    if not grid.crs or not grid.crs.is_projected or grid.crs.linear_units != "metre":
        raise ValueError("Region areas require a projected raster in metres")
    cell_area = abs(grid.transform.a * grid.transform.e - grid.transform.b * grid.transform.d)
    features = []
    disagreement = (cycles != NODATA) & (cycles != 0)
    # Include the component ID when vectorizing so adjacent datums cannot merge.
    labels = np.zeros(cycles.shape, dtype=np.int32)
    codes = np.empty((0, 2), dtype=np.int64)
    if disagreement.any():
        codes, unique_ids = np.unique(
            np.column_stack((components[disagreement], cycles[disagreement])),
            axis=0, return_inverse=True,
        )
        labels[disagreement] = unique_ids + 1
    for geometry, identifier in shapes(labels, mask=disagreement, transform=grid.transform, connectivity=4):
        area = polygon_area(geometry)
        cells = round(area / cell_area)
        if cells < MIN_POLYGON_PIXELS:
            continue
        component, difference = codes[int(identifier) - 1]
        geographic = transform_geom(grid.crs, "EPSG:4326", geometry, precision=7)
        outline = np.array(geographic["coordinates"][0])
        bbox = [*outline.min(axis=0).tolist(), *outline.max(axis=0).tolist()]
        features.append({
            "type": "Feature",
            "geometry": geographic,
            "bbox": bbox,
            "properties": {
                "cycle_difference": int(difference), "reference_component": int(component),
                "pixels": cells, "area_km2": area / 1e6,
            },
        })
    features.sort(key=lambda feature: -feature["properties"]["pixels"])
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}) + "\n", encoding="utf-8")
    return features


def score_stations(event, phases, components, cycles, coherence, grid, folder):
    if "stations" not in event:
        return None, []
    with Path(event["stations"]).open(newline="", encoding="utf-8-sig") as stream:
        stations = [row for row in csv.DictReader(stream) if row["retained"] == "1"]
    if len(stations) != event["expected_station_count"] or len({row["station"] for row in stations}) != len(stations):
        raise ValueError(f"{event['id']}: unexpected original GNSS cohort")
    x, y = transform("EPSG:4326", grid.crs,
                     [float(row["lon"]) for row in stations], [float(row["lat"]) for row in stations])
    rr, cc = rowcol(grid.transform, x, y)
    if not all(0 <= r < grid.height and 0 <= c < grid.width for r, c in zip(rr, cc)):
        raise ValueError(f"{event['id']}: an original GNSS station lies outside the comparison window")
    gps = np.array([float(row["gps_phase"]) for row in stations])
    samples = {name: phase[rr, cc] for name, phase in phases.items()}
    if not all(np.isfinite(value).all() for value in samples.values()):
        raise ValueError(f"{event['id']}: a method is missing a previously retained station")
    old_columns = {"learned": "ours_phase", "denet": "denet_phase", "hyp3_gamma": "hyp3_gamma_phase", "fused": "fused_phase"}
    for method, column in old_columns.items():
        if method in samples and not np.allclose(samples[method], [float(row[column]) for row in stations],
                                                 atol=1e-5, rtol=0):
            raise ValueError(f"{event['id']}: {method} station samples differ from the prior audit")

    disagreement = (cycles != NODATA) & (cycles != 0)
    nearest = distance_transform_edt(~disagreement, sampling=(abs(grid.transform.e), abs(grid.transform.a))) \
        if disagreement.any() else None
    residuals = {name: (sample - gps) * CM_PER_RAD for name, sample in samples.items()}
    centered = {name: residual - residual.mean() for name, residual in residuals.items()}
    output = []
    for index, (row, r, c) in enumerate(zip(stations, rr, cc)):
        val = int(cycles[r, c])
        item = {
            "station": row["station"], "lon": float(row["lon"]), "lat": float(row["lat"]),
            "x_m": x[index], "y_m": y[index], "station_patch_coherence": float(row["coherence"]),
            "pixel_coherence": float(coherence[r, c]),
            "snaphu_component": int(components[r, c]),
            "learned_minus_snaphu_cycles": val if val != NODATA else None,
            "distance_to_disagreement_m": float(nearest[r, c]) if nearest is not None else None,
            "gps_phase_rad": float(gps[index]),
        }
        for name, sample in samples.items():
            item[f"{name}_phase_rad"] = float(sample[index])
            item[f"{name}_aligned_residual_cm"] = float(centered[name][index])
        output.append(item)
    with (folder / "gnss_stations.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    component_ids, component_counts = np.unique(components[rr, cc], return_counts=True)
    n = len(output)
    report = {
        "n": n,
        "snaphu_components": {int(component): int(count) for component, count in zip(component_ids, component_counts)},
        "n_on_mapped_disagreement": sum(row["learned_minus_snaphu_cycles"] not in (None, 0) for row in output),
        "n_outside_comparable_components": sum(row["learned_minus_snaphu_cycles"] is None for row in output),
        "methods": {
            name: {"rmse_cm": float(np.sqrt(np.mean(residual**2))),
                   "leave_one_out_datum_rmse_cm": float(np.sqrt(np.mean((residual * n / (n - 1))**2)))}
            for name, residual in centered.items()
        },
    }
    return report, output


def read_event(event, folder):
    with (folder / "manifest.json").open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    if manifest["event"] != event["id"]:
        raise ValueError(f"Unexpected run manifest in {folder}")
    paths = {
        "wrapped": product_file(event["product"], "wrapped_phase"),
        "coherence": product_file(event["product"], "corr"),
        "learned_roi": resolve_raster(event["learned"]),
    }
    for name, path in paths.items():
        if sha256(path) != manifest["inputs"][name]["sha256"]:
            raise ValueError(f"SNAPHU and local inputs differ for {event['id']}/{name}")
    with rasterio.open(paths["learned_roi"]) as grid:
        if list(grid.shape) != manifest["shape"]:
            raise ValueError(f"{event['id']}: unexpected SNAPHU grid dimensions")
        wrapped, _ = read_exact_window(paths["wrapped"], grid)
        coherence, _ = read_exact_window(paths["coherence"], grid)
        water_mask_path = product_file(event["product"], "water_mask")
        land = read_exact_window(water_mask_path, grid)[0] == 1
        valid = np.isfinite(wrapped) & np.isfinite(coherence) & (coherence > 0)
        rasters = {method: resolve_raster(event[method]) for method in ("learned", "denet", "fused") if method in event}
        rasters["snaphu"] = folder / "snaphu_phase.tif"
        rasters["hyp3_gamma"] = product_file(event["product"], "unw_phase")
        phases = {name: read_exact_window(path, grid)[0] for name, path in rasters.items()}
        components = np.nan_to_num(read_exact_window(folder / "snaphu_components.tif", grid)[0]).astype(np.int32)
        if not np.array_equal(np.isfinite(phases["snaphu"]), valid):
            raise ValueError(f"{event['id']}: SNAPHU support differs from the input mask")
        groups = label(valid)[0]
        pairs = [("learned", "snaphu"), ("denet", "snaphu"), ("hyp3_gamma", "snaphu"),
                 ("learned", "denet"), ("learned", "hyp3_gamma")]
        if "fused" in phases:
            pairs.append(("fused", "snaphu"))
        map_stats = {}
        primary = None
        for first, second in pairs:
            comparison = f"{first}_minus_{second}"
            labels = components if "snaphu" in (first, second) else groups
            support = valid & np.isfinite(phases[first]) & np.isfinite(phases[second])
            differences, offsets = cycle_map(phases[first], phases[second], support, coherence, labels)
            keep = differences != NODATA
            disagrees = keep & (differences != 0)
            high = keep & (coherence >= HIGH_COHERENCE)
            land_support = keep & land
            if not keep.any():
                raise ValueError(f"{event['id']}: no comparable support for {comparison}")
            write_raster(folder / f"{comparison}_cycles.tif", grid, differences, NODATA, description=comparison)
            areas = write_regions(folder / f"{comparison}_regions.geojson", differences, labels, grid)
            map_stats[comparison] = {
                "input_common_pixels": int(support.sum()),
                "comparable_pixels": int(keep.sum()),
                "disagreement_pixels": int(disagrees.sum()),
                "disagreement_fraction": float(disagrees.sum() / keep.sum()),
                "high_coherence_pixels": int(high.sum()),
                "high_coherence_disagreement_fraction": float(disagrees[high].mean()) if high.any() else None,
                "land_comparable_pixels": int(land_support.sum()),
                "land_disagreement_pixels": int((disagrees & land).sum()),
                "land_disagreement_fraction": float(disagrees[land_support].mean()) if land_support.any() else None,
                "polygons_min_9_pixels": len(areas),
                "largest_region": {**areas[0]["properties"], "bbox_lon_lat": areas[0]["bbox"]} if areas else None,
                "datum_by_component": offsets,
            }
            if comparison == "learned_minus_snaphu":
                primary = differences
                land_areas = write_regions(
                    folder / "learned_minus_snaphu_land_regions.geojson",
                    np.where(land, differences, NODATA).astype(np.int16), labels, grid,
                )
                map_stats[comparison]["largest_land_region"] = (
                    {**land_areas[0]["properties"], "bbox_lon_lat": land_areas[0]["bbox"]} if land_areas else None
                )
        gnss, stations = score_stations(event, phases, components, primary, coherence, grid, folder)
        preview = {"event": event["name"], "cycles": primary, "coherence": coherence,
                   "extent": (grid.bounds.left, grid.bounds.right, grid.bounds.bottom, grid.bounds.top),
                   "stations": stations}
    return {"event": event["name"], "gnss": gnss, "maps": map_stats}, preview


def plot_overview(previews, root, columns=2):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.lines import Line2D

    cmap = ListedColormap(["#291654", "#2355a0", "#439cc9", "#ffc27b", "#e46635", "#a11d30"])
    bounds = [-3.5, -2.5, -1.5, 0, 1.5, 2.5, 3.5]
    rows = (len(previews) + columns - 1) // columns
    size = (9.1, 3.1) if columns == 4 else (8.3, 8)
    fig, axs = plt.subplots(rows, columns, figsize=size, layout="constrained", squeeze=False)
    for ax, item in zip(axs.flat, previews):
        support = item["cycles"] != NODATA
        ax.imshow(np.where(support, item["coherence"], np.nan), extent=item["extent"],
                  cmap="Greys", vmin=0, vmax=1.6, interpolation="nearest")
        values = np.where(support & (item["cycles"] != 0), np.clip(item["cycles"], -3, 3), np.nan)
        colors = ax.imshow(values, extent=item["extent"], cmap=cmap,
                           norm=BoundaryNorm(bounds, cmap.N), interpolation="nearest")
        for row in item["stations"]:
            cycle = row["learned_minus_snaphu_cycles"]
            marker = "D" if cycle not in (None, 0) else ("x" if cycle is None else "o")
            if marker == "x":
                ax.scatter(row["x_m"], row["y_m"], marker=marker, s=27, color="black", linewidths=.8)
            else:
                ax.scatter(row["x_m"], row["y_m"], marker=marker, s=27,
                           facecolors="#ffe462" if marker == "D" else "white",
                           edgecolors="black", linewidths=.7)
                if marker == "D":
                    ax.annotate(row["station"], (row["x_m"], row["y_m"]), xytext=(6, -8),
                                textcoords="offset points", color="black", fontsize=8,
                                bbox={"facecolor": "white", "edgecolor": "none", "alpha": .9, "pad": 1})
        ax.set_title(item["event"], loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_frame_on(False)
        if columns == 4:
            left, right, bottom, top = item["extent"]
            x = left + 0.05 * (right - left)
            y = bottom + 0.07 * (top - bottom)
            ax.plot([x, x + 20000], [y, y], color="#111111", linewidth=1.3, solid_capstyle="butt")
            ax.annotate("20 km", (x + 10000, y), xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=6.5,
                        bbox={"facecolor": "white", "edgecolor": "none", "alpha": .87, "pad": .6})
    colorbar = fig.colorbar(colors, ax=axs, orientation="horizontal", ticks=[-3, -2, -1, 1, 2, 3],
                            location="bottom", fraction=0.055, shrink=.78)
    colorbar.set_ticklabels(["≤−3", "−2", "−1", "+1", "+2", "≥+3"])
    colorbar.set_label("Learned MCF minus SNAPHU (cycles)")
    handles = [
        Line2D([], [], linestyle="", marker="o", markeredgecolor="black", markerfacecolor="white",
               label="Retained GNSS station"),
        Line2D([], [], linestyle="", marker="D", markeredgecolor="black", markerfacecolor="#ffe462",
               label="GNSS station on disagreement"),
    ]
    if any(row["learned_minus_snaphu_cycles"] is None for item in previews for row in item["stations"]):
        handles.append(Line2D([], [], linestyle="", marker="x", color="black",
                              label="GNSS station outside map support"))
    fig.legend(handles=handles, loc="outside upper center", ncol=len(handles), fontsize=9, frameon=False)
    name = "cycle_disagreement_overview_row" if columns == 4 else "cycle_disagreement_overview"
    fig.savefig(root / f"{name}.png", dpi=250)
    fig.savefig(root / f"{name}.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/sentinel1_snaphu_validation.json"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--overview-columns", type=int, choices=(2, 4), default=2)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    results, previews = zip(*(read_event(event, args.run / event["id"]) for event in config["events"]))
    (args.run / "comparison.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    plot_overview(previews, args.run, columns=args.overview_columns)
    for result in results:
        print(result["event"], result["gnss"], flush=True)


if __name__ == "__main__":
    main()
