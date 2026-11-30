# Independent reference coverage of Sentinel-1 cycle disagreements

Station coordinates were sampled at the containing pixel of the learned-minus-SNAPHU cycle rasters. This location screen includes previously excluded stations. Residuals use the HyP3 phase convention and convert phase to centimetres using the Sentinel-1 wavelength. Each candidate was withheld from the datum fit.

| Event and station | Learned minus SNAPHU | Mean 5 × 5 coherence | Datum support | Learned residual (cm) | SNAPHU residual (cm) |
| --- | ---: | ---: | --- | ---: | ---: |
| Ridgecrest P595 | −2 cycles | 0.359 | 20 retained stations | −0.02 | +5.52 |
| Kumamoto J773 | +1 cycle | 0.891 | 40 other retained stations | +0.82 | −1.95 |
| Kumamoto J773, NGL offsets | +1 cycle | 0.891 | 37 other stations matched to GSI | +0.72 | −2.05 |
| Kumamoto J773, GSI offsets | +1 cycle | 0.891 | Same 37 other matched stations | +1.42 | −1.36 |

P595 falls inside the largest Ridgecrest land disagreement region (58.144 km²), and the two-cycle difference holds across all 25 pixels in its 5 × 5 neighbourhood. Patch-mean residuals are +0.07 cm for learned MCF and +5.62 cm for SNAPHU. The earlier coherence gate excluded P595, so this is a sensitivity result. DENet and HyP3 GAMMA agree locally with learned MCF after datum adjustment. The Floyd et al. cumulative horizontal offset table has 60 surveyed and continuous sites, of which 38 fall on comparable radar pixels. Its sole hit is P595, which was also in the local GNSS offset table. [Floyd et al., Supplementary Table S3](https://escholarship.org/content/qt35f764tv/qt35f764tv.pdf?t=qoh511)

In Kumamoto, the GSI download contains 78 offsets, of which 42 fall on comparable pixels. Its one hit is station 960773, the same monument as J773 to within 0.23 m. On the matched cohort of 38 stations the nearest-coordinate distances are all below 0.26 m. The GSI offset interval is 15–29 April, the NGL estimates use 1–7 April and 20–27 April windows, and the Sentinel-1 pair is 8–20 April 2016. The local method ranking is sensitive to the reference used. [GSI GNSS offsets](https://research-opendata.gsi.go.jp/tech_data/2025-006-S/download-e.html)

No Amatrice hits were found in either local offset table. Gorkha SIM4 was the only site of 33 from Gualandi et al. Table 1 inside the saved raster bounds. Its comparison pixel is zero cycles. The study used SIM4 for postseismic analysis. [Gualandi et al. station table](https://web.gps.caltech.edu/~avouac/publications/Gualandi_2017Tecto_Gorkha.pdf)

## Dense reference screening

- Ridgecrest USGS WorldView horizontal and vertical displacement fields are independent of the Sentinel-1 unwrapping. The USGS metadata bounding box contains all of the largest land departure and 38,317 mapped disagreement pixels. Usable coverage and line-of-sight precision require an audit of the actual optical rasters and acquisition intervals. The two-cycle separation is 5.55 cm LOS. [USGS WorldView release](https://www.usgs.gov/data/displacement-and-strain-field-2019-ridgecrest-earthquakes-derived-analysis-worldview-optical) · [Catalog extent](https://catalog.data.gov/dataset/displacement-and-strain-field-from-the-2019-ridgecrest-earthquakes-derived-from-analy-2021)
- Kumamoto's public pre/post lidar footprints overlap each other within the SAR crop, but none of the 14,934 SAR cell centres in the common footprint has a valid cycle comparison. These specific lidar scans are unsuitable for judging the mapped disagreements. The GSI ALOS-2 pixel offsets remain a possible independent-observation cross-check, subject to differences in geometry, timing and precision. [Pre-event lidar](https://portal.opentopography.org/datasetMetadata?otCollectionID=OT.052018.2444.2) · [Post-event lidar](https://portal.opentopography.org/datasetMetadata?otCollectionID=OT.052018.2444.1) · [GSI ALOS-2 products](https://research-opendata.gsi.go.jp/tech_data/2025-006-S/download-e.html)

## Ridgecrest follow-up

P595 remains closer to learned MCF and HyP3 GAMMA in two additional offset calculations. All methods use the same station set within each calculation. The short daily windows use 1–3 and 15–17 July 2019. The first SAR acquisition preceded the July 4 foreshock, so the mixed July 4 daily GNSS solution was skipped. The rapid check sums both event offsets only where both are available and uses the original station coordinates for all geometry. These are sensitivity checks on the offsets from NGL at the same monuments. [NGL P595 daily position series](https://geodesy.unr.edu/gps_timeseries/IGS20/tenv3/IGS20/P595.tenv3)

| GNSS offset calculation | Other stations fixing the datum | P595 learned MCF absolute residual (cm) | P595 standalone SNAPHU absolute residual (cm) |
| --- | ---: | ---: | ---: |
| Original daily intervals | 20 | 0.02 | 5.52 |
| Short daily intervals | 20 | 0.27 | 5.27 |
| Sum of rapid 5-minute earthquake offsets | 17 | 0.63 | 6.18 |

The published UC San Diego LOS data offer a spatial comparison from separately processed versions of the same July 4–16 Sentinel-1 T071 acquisitions. The source uses GMTSAR preprocessing, a 100 m Gaussian phase filter and SNAPHU after swath merging. The archived `S1_los_T071.lltnde` measurements are posted at 500 m spacing and use positive motion toward the satellite. All local rasters were sampled at the archive locations with that sign. Each local solution was shifted by a constant median LOS difference on 6,164 control points within 20 km of the main region and at least 1 km from any mapped cycle disagreement, with coherence of at least 0.5. [UC San Diego processing and LOS release](https://topex.ucsd.edu/SV_7.1/index.html)

| Region points | Count | Median absolute LOS difference from UCSD, learned MCF (cm) | HyP3 GAMMA (cm) | Standalone SNAPHU (cm) |
| --- | ---: | ---: | ---: | ---: |
| All comparable points inside the two-cycle region | 233 | 0.15 | 0.15 | 5.50 |
| At least 500 m inside, with coherence ≥ 0.5 | 105 | 0.13 | 0.13 | 5.50 |

The published SNAPHU solution supports the same local branch as learned MCF and HyP3 GAMMA. Shared radar acquisitions limit what the spatial comparison establishes about absolute displacement. These errors describe one spatially correlated region. The result is evidence of sensitivity to the processing configuration. The two pipelines differ in preprocessing, footprint and potentially solver settings, so this comparison does not isolate the cause of the difference. The plot is in [ridgecrest_cycle_reference_check.pdf](ridgecrest/ridgecrest_cycle_reference_check.pdf).

The WorldView USGS metadata specifies 2014 pre-event imagery and July–August 2019 post-event imagery, without a formal accuracy test. A second public 1 m optical product from Antoine et al. provides all three displacement components. Its published horizontal discrepancies against three GNSS sites range from 4 to 44 cm, and the optical mosaics include several additional weeks of postseismic motion. Either optical product requires a localized accuracy and acquisition-date screen before a quantitative comparison with the 5.55 cm LOS separation. [USGS metadata](https://data.usgs.gov/datacatalog/metadata/USGS.5ed5441482ce2832f047ef53.xml) · [Antoine et al. optical maps](https://data.mendeley.com/datasets/nj3khvs4yw/2) · [Optical methods and accuracy check](https://www.ipgp.fr/~klinger/web_Yann/papiers/antoine_bssa21.pdf)
