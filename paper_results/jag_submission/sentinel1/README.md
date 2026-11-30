# Sentinel-1 SNAPHU and cycle-disagreement audit

SNAPHU was run separately from the ASF HyP3 GAMMA MCF processor on the exact saved comparison windows for Ridgecrest, Amatrice, Kumamoto and Gorkha. No raster was resampled. The run used the original wrapped phase, measured HyP3 coherence, a valid positive-coherence input mask, smooth statistical costs, 16 effective looks and MCF initialization. The cost mode and effective looks were fixed before checking GNSS agreement. The effective looks carry over the numerical setting from the C-band calibration, which used a phase proxy. This field run uses the measured coherence raster. Each window was solved as one tile. Input hashes and the SNAPHU version are recorded in each event manifest. The largest phase rewrap error was below 0.00015 rad.

## GNSS comparison

The station set was frozen to the previous corrected audit. All 20 Ridgecrest, 18 Amatrice and 41 Kumamoto stations are inside SNAPHU component 1. All methods use the same stations and the HyP3 phase sign for the projected GNSS observations. RMSE is relative LOS agreement after fitting one constant datum per method. Each event's station CSV also provides unrounded phase and residuals. Actual acquisition-to-GNSS window offsets are documented in the previous audit.

| Event | Retained stations | Learned MCF RMSE (cm) | SNAPHU RMSE (cm) | DENet RMSE (cm) | HyP3 GAMMA RMSE (cm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ridgecrest | 20 | 1.807 | 1.807 | 1.807 | 1.807 |
| Amatrice | 18 | 1.913 | 1.913 | 1.913 | 1.913 |
| Kumamoto | 41 | 2.362 | 2.377 | 2.362 | 2.377 |

Kumamoto's fused result is 2.362 cm. At station J773, learned MCF, DENet and the fused method differ from both conventional solutions by one cycle. Fitting the datum on the other 40 stations gives a residual of about +0.82 cm for the three learned outputs and -1.95 cm for SNAPHU and GAMMA. No retained Ridgecrest or Amatrice station lies on a learned-versus-SNAPHU cycle disagreement. The closest retained stations are about 6.43 km and 1.90 km away, respectively, measured between raster cell centers. Gorkha has no GNSS comparison.

## Finding the mapped areas

Open the overview PDF for a visual comparison. For exact locations, load an event's signed `*_cycles.tif` or WGS84 `*_regions.geojson` in QGIS. A value of +1 in `learned_minus_snaphu_cycles.tif` is one additional learned-MCF cycle after a relative datum adjustment. White background outside the comparable footprint has no score. Stations and their mapped cycle differences are listed in `gnss_stations.csv`.

For SNAPHU comparisons, the relative phase and modal integer datum are taken within each positive SNAPHU connected component using its coherent support where available. Comparisons between other methods use connected input support. The masks exclude unavailable data and residual wrapped-phase disagreement above 0.1 rad after the fractional datum adjustment. Polygon layers contain contiguous areas with the same signed difference and at least nine pixels. The GeoTIFFs retain smaller differences. Additional `*_land_regions.geojson` files for learned-versus-SNAPHU use the HyP3 land mask for spatial inspection. The land mask does not change the solver inputs or the station cohort. These maps locate relative disagreements that can be checked against independent observations.

| Event | Comparable pixels | Pixels with a cycle difference | Comparable land pixels with a cycle difference | Largest land region | Retained stations on a difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ridgecrest | 2,296,920 | 38,637 | 1.465% | 58.14 km², -2 cycles | 0 of 20 |
| Amatrice | 1,032,503 | 400 | 0.039% | 0.58 km², +1 cycle | 0 of 18 |
| Kumamoto | 2,383,411 | 57,385 | 2.196% | 144.20 km², +1 cycle | 1 of 41 |
| Gorkha | 993,451 | 64 | 0.006% | Below polygon threshold | — |

The largest land region bounds are available in comparison.json. They span approximately 117.489–117.337° W and 35.586–35.721° N at Ridgecrest, and 130.451–130.715° E and 32.605–32.726° N at Kumamoto. These are bounding boxes around the actual polygons.

## Reproduction

Run from the project root with the frozen config and the original products, saved comparison rasters and audited station CSVs. The first command requires snaphu-py and can be run on the authorized Linux server. Bring back the per-event manifests and the SNAPHU phase and component TIFFs for the second command.

```bash
python -m scripts.run_sentinel1_snaphu --out results/sentinel1_snaphu_jag --jobs 4
python -m scripts.map_sentinel1_cycle_disagreement --run results/sentinel1_snaphu_jag
```

The project configuration is configs/sentinel1_snaphu_validation.json. See the [SNAPHU Python API source](https://github.com/isce-framework/snaphu-py/blob/main/src/snaphu/_unwrap.py) for component and masking conventions.
