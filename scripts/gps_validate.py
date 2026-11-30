"""Compare unwrapped phase rasters with independent GNSS LOS offsets.

The default reference is the full-scene HyP3 GAMMA MCF product. A separately
computed reference raster can be passed explicitly with --reference NAME=PATH.
The GNSS phase sign comes from the product convention.

GPS CSV columns (meters, WGS84):  station,lon,lat,de,dn,du[,se,sn,su]
The offsets must span the interferogram (2019-07-04 13:51 -> 2019-07-16), i.e. the
cumulative M6.4 + M7.1 coseismic displacement. Sources: Nevada Geodetic Lab event
offsets, EarthScope/UNAVCO coseismic offsets, or a published Ridgecrest table.

    python -m scripts.gps_validate \\
        --product data/S1_data/S1AA_20190704T135158_20190716T135159_VVP012_INT80_G_ueF_1138 \\
        --ours outputs/ridgecrest_learned_unw.tif \\
        --gps ridgecrest_gps.csv --out outputs/gps
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
from contextlib import ExitStack

import numpy as np

# Radar wavelength (m). Set via --wavelength for non-C-band sensors:
#   Sentinel-1 C-band   0.055465763
#   ALOS-2 / NISAR L     0.2384   (1257.5 MHz)
#   ALOS-1 PALSAR L      0.2360
LAMBDA_C_BAND = 0.055465763


def _find(d, tag):
    h = glob.glob(os.path.join(d, f"*{tag}.tif"))
    if not h:
        raise FileNotFoundError(f"no *{tag}.tif in {d!r}")
    if len(h) != 1:
        raise ValueError(f"multiple *{tag}.tif files in {d!r}")
    return h[0]


def read_gps(path):
    """Read one offset file (NGL whitespace `Sta Lon Lat de dn du ...` or CSV with a
    header). Returns {station: {lon,lat,de,dn,du}} in METERS."""
    with open(path) as f:
        lines = [l for l in f if l.strip() and not l.lstrip().startswith("#")]
    if not lines:
        return {}
    toks0 = lines[0].replace(",", " ").split()
    # normalise header names: 'de(m)' -> 'de', 'Lon' -> 'lon'
    norm = [t.lower().split("(")[0].strip() for t in toks0]
    has_hdr = any(t in ("lon", "longitude") for t in norm)
    hdr = norm if has_hdr else None
    rows = {}
    for line in lines[1:] if has_hdr else lines:
        t = line.replace(",", " ").split()
        if len(t) < 6:
            continue
        if hdr:
            d = {hdr[i]: t[i] for i in range(min(len(hdr), len(t)))}
            sta = d.get("sta", d.get("station", d.get("site", t[0])))
            lon, lat = float(d["lon"]), float(d["lat"])
            de, dn, du = float(d["de"]), float(d["dn"]), float(d["du"])
        else:                                            # NGL order: Sta Lon Lat de dn du
            sta, lon, lat, de, dn, du = t[0], float(t[1]), float(t[2]), float(t[3]), float(t[4]), float(t[5])
        rows[sta] = dict(station=sta, lon=lon, lat=lat, de=de, dn=dn, du=du)
    return rows


def load_offsets(paths):
    """Sum coseismic offsets across event files (cumulative displacement)."""
    total = {}
    for p in paths:
        for sta, r in read_gps(p).items():
            if sta in total:
                for k in ("de", "dn", "du"):
                    total[sta][k] += r[k]
            else:
                total[sta] = dict(r)
    return list(total.values())


def _raster_index(src, lon, lat):
    from rasterio.warp import transform as warp_transform

    xs, ys = warp_transform("EPSG:4326", src.crs, [lon], [lat])
    row, col = src.index(xs[0], ys[0])
    if not (0 <= row < src.height and 0 <= col < src.width):
        return None
    return row, col


def sample_at(src, lon, lat):
    """Sample a valid raster cell at a WGS84 longitude and latitude."""
    index = _raster_index(src, lon, lat)
    if index is None:
        return None
    row, col = index
    value = src.read(1, window=((row, row + 1), (col, col + 1)), masked=True)[0, 0]
    return float(value) if not np.ma.is_masked(value) and np.isfinite(value) else None


def sample_patch_mean(src, lon, lat, win=2):
    """Mean of a (2*win+1)^2 patch around a WGS84 lon/lat (reproject to raster CRS).

    Used for coherence, where a single-pixel value is noisy: a station's local
    decorrelation is better described by a small neighbourhood mean. Returns None
    if the centre falls outside the raster.
    """
    index = _raster_index(src, lon, lat)
    if index is None:
        return None
    row, col = index
    r0, r1 = max(row - win, 0), min(row + win + 1, src.height)
    c0, c1 = max(col - win, 0), min(col + win + 1, src.width)
    patch = src.read(1, window=((r0, r1), (c0, c1)), masked=True).astype(np.float64)
    patch = np.ma.masked_invalid(patch)
    return float(patch.mean()) if patch.count() else None


def gps_phase_from_enu(station, theta, phi, wavelength=LAMBDA_C_BAND):
    """Project ENU offsets to HyP3 phase, with motion toward the sensor negative."""
    look = np.array([np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), np.sin(theta)])
    displacement = np.array([station["de"], station["dn"], station["du"]])
    return float((-4.0 * np.pi / wavelength) * (displacement @ look))


def _named_raster(value):
    name, separator, path = value.partition("=")
    if not name or not separator or not path or name.lower() in {"gps", "station", "coherence"}:
        raise argparse.ArgumentTypeError("expected NAME=PATH with an unreserved method name")
    return name, path


def main():
    import rasterio

    ap = argparse.ArgumentParser()
    ap.add_argument("--product", required=True, help="HyP3 product dir")
    ap.add_argument("--ours", default=None, help="our unwrapped GeoTIFF (shorthand for --method ours=PATH)")
    ap.add_argument("--method", action="append", default=[], type=_named_raster, metavar="NAME=PATH",
                    help="additional unwrapped GeoTIFF to score, repeatable "
                         "(e.g. --method phasenet2=outputs/rc_phasenet2.tif)")
    ap.add_argument("--reference", type=_named_raster, metavar="NAME=PATH",
                    help="independently generated reference raster; default is bundled HyP3 GAMMA")
    ap.add_argument("--gps", required=True, nargs="+",
                    help="one or more offset files (summed); NGL .txt or CSV. "
                         "Pass both Ridgecrest events to get the cumulative offset.")
    ap.add_argument("--out", default="outputs/gps")
    ap.add_argument("--wavelength", type=float, default=LAMBDA_C_BAND,
                    help="radar wavelength in m (C-band 0.0555 default; L-band ~0.2384)")
    ap.add_argument("--min-coherence", type=float, default=0.0,
                    help="drop stations whose local coherence (patch mean of the "
                         "product's *_corr.tif) is below this, BEFORE scoring. 0 = "
                         "keep all. Removes aliased/decorrelated pixels where the "
                         "wrapped phase does not determine the answer, on a physical "
                         "basis rather than post-hoc (see paper Sec. IV-C).")
    ap.add_argument("--coh-win", type=int, default=2,
                    help="half-width of the coherence patch (default 2 -> 5x5).")
    args = ap.parse_args()
    if not np.isfinite(args.wavelength) or args.wavelength <= 0:
        ap.error("--wavelength must be finite and positive")
    if not 0 <= args.min_coherence <= 1 or args.coh_win < 0:
        ap.error("coherence must be in [0, 1] and the patch half-width must be nonnegative")

    methods = {}
    if args.ours:
        methods["ours"] = args.ours
    for name, path in args.method:
        if name in methods:
            ap.error(f"duplicate method {name!r}")
        methods[name] = path
    if not methods:
        raise SystemExit("Give at least one --ours or --method NAME=PATH.")

    reference_name, reference_path = args.reference or ("hyp3_gamma", _find(args.product, "_unw_phase"))
    if reference_name in methods:
        ap.error(f"reference name {reference_name!r} duplicates a method")
    methods = {reference_name: reference_path, **methods}
    theta_f = _find(args.product, "_lv_theta")
    phi_f = _find(args.product, "_lv_phi")
    corr_f = _find(args.product, "_corr")

    gps = load_offsets(args.gps)
    print(f"loaded {len(gps)} stations from {len(args.gps)} offset file(s)")
    recs = []
    with ExitStack() as stack:
        src_t, src_p, src_c = [
            stack.enter_context(rasterio.open(path)) for path in (theta_f, phi_f, corr_f)
        ]
        srcs = {name: stack.enter_context(rasterio.open(path)) for name, path in methods.items()}
        for station in gps:
            lon, lat = station["lon"], station["lat"]
            th, ph = (sample_at(src, lon, lat) for src in (src_t, src_p))
            if th is None or ph is None or not all(np.isfinite(station[key]) for key in ("de", "dn", "du")):
                continue
            phases = {name: sample_at(src, lon, lat) for name, src in srcs.items()}
            if phases[reference_name] is None:
                continue
            recs.append(dict(station=station["station"], lon=lon, lat=lat,
                             gps=gps_phase_from_enu(station, th, ph, args.wavelength),
                             coherence=sample_patch_mean(src_c, lon, lat, win=args.coh_win),
                             phases=phases))

    if not recs:
        raise SystemExit("No GPS stations fell within the scene/coverage.")
    gps_p = np.array([r["gps"] for r in recs])
    phase = {name: np.array([r["phases"][name] for r in recs], dtype=float) for name in methods}

    def resid_rmse(pred, gt, m):
        d = pred[m] - gt[m]
        d = d - d.mean()                                # remove the reference constant
        return float(np.sqrt((d ** 2).mean()))

    n_all = len(recs)
    m_all = np.ones(n_all, bool)
    cm = args.wavelength / (4 * np.pi) * 100

    print()
    print(f"=== GPS validation ({n_all} stations in scene) ===")
    common = np.logical_and.reduce([np.isfinite(value) for value in phase.values()])

    # Coherence gate: drop stations at decorrelated/aliased pixels a priori and
    # identically for every method, so the comparison is not decided by pixels
    # where the wrapped phase does not determine the answer (paper Sec. IV-C).
    if args.min_coherence > 0:
        coh_arr = np.array([r["coherence"] for r in recs], dtype=float)
        keep = np.isfinite(coh_arr) & (coh_arr >= args.min_coherence)
        dropped = [(r["station"], value) for r, value, k in zip(recs, coh_arr, common & ~keep) if k]
        common &= keep
        print(f"  coherence gate (>= {args.min_coherence:.2f}, {2*args.coh_win+1}x"
              f"{2*args.coh_win+1} patch): dropped {len(dropped)} common station(s)"
              + (": " + ", ".join(f"{s}({c:.2f})" for s, c in dropped) if dropped else ""))

    print(f"{'method':16s}{'n':>4}{'RMSE (rad)':>12}{'RMSE (cm)':>11}")
    rows = []
    if common.sum() >= 3:
        for name, values in phase.items():
            rows.append((name, int(common.sum()), resid_rmse(values, gps_p, common)))
        for n, k, r in sorted(rows, key=lambda x: x[2]):
            print(f"{n:16s}{k:>4}{r:>12.3f}{r*cm:>11.1f}")
    else:
        print(f"  only {int(common.sum())} stations common to all methods -- "
              f"pass fewer --method args or a larger ROI")
    r_all = resid_rmse(phase[reference_name], gps_p, m_all)
    print()
    print(f"  reference: {reference_name} over all {n_all} in-scene stations "
          f"{r_all:.3f} rad ({r_all*cm:.1f} cm)  [NOT comparable to the table: "
          f"different station set]")

    # per-station table + scatter
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out + "_stations.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["station", "lon", "lat", "coherence", "gps_phase", "retained"]
                   + [f"{name}_phase" for name in methods])
        for r, retained in zip(recs, common):
            w.writerow([r["station"], r["lon"], r["lat"], r["coherence"], r["gps"], int(retained)]
                       + [r["phases"][name] for name in methods])
    print(f"  per-station: {args.out}_stations.csv")
    if common.sum() < 3:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, a = plt.subplots(figsize=(6, 6))
        gps_common = gps_p[common]
        for name, values in phase.items():
            selected = values[common]
            a.plot(gps_common, selected - (selected - gps_common).mean(),
                   "o" if name == reference_name else "s", label=name, alpha=0.7)
        lim = [gps_common.min(), gps_common.max()]
        a.plot(lim, lim, "k--", lw=1)
        a.set_xlabel("GPS LOS phase (rad)"); a.set_ylabel("InSAR unwrapped (rad, ref-aligned)")
        a.legend(frameon=False); fig.tight_layout()
        fig.savefig(args.out + "_scatter.png", dpi=130)
        fig.savefig(args.out + "_scatter.pdf")
        print(f"  scatter: {args.out}_scatter.png (+ .pdf)")
    except Exception as e:
        print(f"  (scatter skipped: {e})")


if __name__ == "__main__":
    main()
