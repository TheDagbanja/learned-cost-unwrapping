# Ridgecrest SNAPHU cost and footprint sensitivity

This comparison uses the Sentinel-1 descending T071 pair from 4–16 July 2019. The original 1,536 × 1,536 window is evaluated at one, four, eight and sixteen effective looks under both smooth and deformation costs. Wider 1,792 × 1,792 and 2,048 × 2,048 windows add 128 and 256 pixels on each edge and use the original smooth 16-look setting. Every solve uses the same geocoded wrapped phase and measured HyP3 coherence, the positive-coherence input mask, minimum-cost-flow initialization and one tile. The repeat of the original smooth 16-look phase raster is pixel-identical to the primary baseline. The input hashes and per-case rewrapping checks are in the manifests.

Evaluation uses the fixed 9,085-pixel region from the primary comparison. The SNAPHU component with the most retained GNSS stations supplies the datum support. All nine configurations with a positive component at the retained stations include all 20 datum stations in that component. For the UCSD comparison, the datum uses coherent controls outside the mapped disagreements, and the target locations lie at least 500 m inside the region with coherence of at least 0.5. Blank CSV values indicate unavailable support for that metric.

| Solve | Region pixels in datum component | Learned minus SNAPHU at P595 (cycles) | P595 absolute GNSS residual (cm) | UCSD median absolute difference (cm) | UCSD positions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Smooth, 1 look | 0 | — | — | — | 0 |
| Smooth, 4 looks | 6,121 | −2 | 5.52 | 5.50 | 79 |
| Smooth, 8 looks | 8,782 | −2 | 5.52 | 5.50 | 105 |
| Smooth, 16 looks | 9,085 | −2 | 5.52 | 5.50 | 105 |
| Deformation, 1 look | 0 | — | — | — | 0 |
| Deformation, 4 looks | 3,044 | — | — | 0.13 | 57 |
| Deformation, 8 looks | 7,593 | 0 | 0.02 | 0.13 | 105 |
| Deformation, 16 looks | 8,346 | 0 | 0.02 | 0.13 | 105 |
| Smooth, 16 looks, 128-pixel expansion | 9,084 | −2 | 5.52 | 5.50 | 105 |
| Smooth, 16 looks, 256-pixel expansion | 9,085 | −2 | 5.52 | 5.50 | 105 |

The one-look deformation solve returns a phase raster but no positive SNAPHU component. Changing the cost model at eight or sixteen looks accounts for the two-cycle discrepancy at P595 on the same inputs. Both footprint expansions retain the smooth-mode branch. The comparison verifies local behavior on one event. The UCSD reference uses the same Sentinel-1 acquisitions and separate GMTSAR/SNAPHU processing, while the station observation is independent of the radar. [UCSD LOS release](https://topex.ucsd.edu/SV_7.1/index.html)

Reproduce from the repository root with the four-event baseline and the UCSD original LOS archive available.

```bash
python -m scripts.run_ridgecrest_snaphu_sensitivity --out results/ridgecrest_snaphu_sensitivity_replay --padding 128 --jobs 3
python -m scripts.score_ridgecrest_snaphu_sensitivity --runs results/ridgecrest_snaphu_sensitivity_replay --ucsd-archive data/Ridgecrest/SV_los_original.zip
python -m scripts.run_ridgecrest_snaphu_sensitivity --group footprint --padding 256 --out results/ridgecrest_snaphu_sensitivity_256_replay --jobs 1
python -m scripts.score_ridgecrest_snaphu_sensitivity --runs results/ridgecrest_snaphu_sensitivity_256_replay --ucsd-archive data/Ridgecrest/SV_los_original.zip --allow-incomplete
```
