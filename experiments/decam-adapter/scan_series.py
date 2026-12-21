"""DECam scan integration driver: feed a residual cube into the production
matched-filter shift-and-stack scanner.

The production scanner (experiments/tess-tno2-sector19/matched_filter_scan.py)
is instrument-agnostic in its core math but TESS-flavored in its driver: the
TESS driver runs pilot.clean for temporal self-subtraction, per-row noise
correction and cadence-based quality weighting — none of which apply to DECam
cutout series, where build_residual_cube already removed the static sky
against an 11-year median. This driver replaces only frame preparation and
keeps everything downstream: Gaussian-kernel matched filtering, exact-path
shift stacking, GPU scan, noise calibration.

Linear-motion approximation only in this increment: intra-night to few-night
baselines where parallax and acceleration are sub-pixel. dx/dy path offsets
are zero.

Usage:
  python scan_series.py <series-dir> [--inject-vx -200] [--inject-flux 5000]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from astropy.wcs import WCS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tess-tno2-sector19"))

import matched_filter_scan as mf
import blind_search


def load_series(series_dir):
    series_dir = Path(series_dir)
    cube_data = np.load(series_dir / "residual-cube.npz")
    residuals = cube_data["residuals"]
    index = json.loads((series_dir / "series-index.json").read_text())
    from collections import Counter
    band = Counter(m["filter"] for m in index).most_common(1)[0][0]
    metas = [m for m in index if m["filter"] == band]
    return residuals, metas, band


def frame_times_days(metas):
    from astropy.time import Time
    times = Time([m["date_obs"].replace(" ", "T")[:19] for m in metas], format="isot", scale="utc")
    jd = times.jd
    return jd - np.median(jd), float(np.median(jd))


def static_source_mask(cube, noise_scale, threshold_noise=60.0, dilate=6):
    """Mask pixels carrying a static source bright enough that PSF-mismatch
    subtraction residuals exceed the noise: residual amplitude scales with
    source flux times fractional mismatch (a few percent), so only sources
    tens of noise-sigmas above sky can artifact. noise_scale is the per-frame
    residual noise (scaled units). Returns boolean valid mask."""
    from scipy.ndimage import binary_dilation
    median_sky = np.nanmedian(cube, axis=0)
    finite = np.isfinite(median_sky)
    sky = np.nanmedian(median_sky[finite])
    source = finite & (median_sky > sky + threshold_noise * noise_scale)
    mask = ~binary_dilation(source, iterations=dilate)
    mask &= finite
    return mask


def prepare_decam_frames(residuals, filter_sigma=2.2, clip_sigma=8.0, mask_sigma=20.0, static_mask=None):
    """DECam analog of prepare_matched_filter_frames without pilot.clean.

    Frames arrive static-sky subtracted and exposure-time scaled. Noise is
    background-dominated and uniform to first order; per-frame scale is the
    robust MAD of the central region. The Gaussian-kernel convolution math is
    identical to the production path.
    """
    nt, ny, nx = residuals.shape
    raw = residuals.astype(np.float64)
    scale_frames = np.empty(nt)
    core = np.s_[ny // 4: 3 * ny // 4, nx // 4: 3 * nx // 4]
    for i in range(nt):
        r = raw[i][core]
        r = r[np.isfinite(r)]
        scale_frames[i] = max(float(np.median(np.abs(r - np.median(r))) * 1.4826), 1e-12)
    numerator = np.empty_like(raw)
    inverse_variance = np.empty_like(raw)
    kernel = mf.gaussian_kernel1d(filter_sigma)
    kernel_sq = kernel ** 2
    frame_weights = np.ones(nt)
    for i in range(nt):
        scale = scale_frames[i]
        frame = raw[i]
        valid = np.isfinite(frame)
        if static_mask is not None:
            valid &= static_mask
        if mask_sigma > 0:
            valid &= np.abs(frame) < mask_sigma * scale
        clipped = np.clip(frame, -clip_sigma * scale, clip_sigma * scale)
        weighted_flux = np.where(valid, clipped / scale ** 2, 0.0)
        inv_var = np.where(valid, 1.0 / scale ** 2, 0.0)
        numerator[i] = mf.separable_convolve2d(weighted_flux, kernel)
        inverse_variance[i] = mf.separable_convolve2d(inv_var, kernel_sq)
    return (
        np.ascontiguousarray(numerator),
        np.ascontiguousarray(inverse_variance),
        frame_weights,
        scale_frames,
    )


def inject_mover(residuals, vx, vy, flux, sigma=2.2):
    """Add a linear mover with a Gaussian profile into the residual cube.

    flux in the cube's scaled units (ADU/s amplitude integrated). Positions
    are relative to the center frame in time index order; tau passed in days.
    """
    nt, ny, nx = residuals.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    injected = residuals.copy()
    return injected  # replaced by caller path below; kept for API clarity


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("series_dir")
    ap.add_argument("--filter-sigma", type=float, default=2.2)
    ap.add_argument("--mask-threshold", type=float, default=60.0, help="static-source mask threshold in noise sigmas above sky; 0 disables masking")
    ap.add_argument("--vx-min", type=float, default=-450.0)
    ap.add_argument("--vx-max", type=float, default=-20.0)
    ap.add_argument("--vy-min", type=float, default=-100.0)
    ap.add_argument("--vy-max", type=float, default=100.0)
    ap.add_argument("--v-step", type=float, default=5.0)
    ap.add_argument("--margin", type=int, default=8)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--inject-vx", type=float, default=None)
    ap.add_argument("--inject-vy", type=float, default=0.0)
    ap.add_argument("--inject-flux", type=float, default=3.0)
    ap.add_argument("--inject-x", type=float, default=None)
    ap.add_argument("--inject-y", type=float, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    residuals, metas, band = load_series(args.series_dir)
    tau, ref_jd = frame_times_days(metas)
    print(f"cube: {residuals.shape[0]} epochs ({band}), tau span {tau.min():.3f}..{tau.max():.3f} d", flush=True)

    if args.inject_vx is not None:
        nt, ny, nx = residuals.shape
        x0 = args.inject_x if args.inject_x is not None else nx / 2 - args.inject_vx * tau.mean()
        y0 = args.inject_y if args.inject_y is not None else ny / 2
        yy, xx = np.mgrid[0:ny, 0:nx]
        for i in range(nt):
            cx = x0 + args.inject_vx * tau[i]
            cy = y0 + args.inject_vy * tau[i]
            amp = args.inject_flux / (2 * np.pi * args.filter_sigma ** 2)
            residuals[i] = residuals[i] + amp * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * args.filter_sigma ** 2))
        print(f"injected mover: start ({x0 + args.inject_vx * tau[0]:.1f},{y0:.1f}) flux~{args.inject_flux}", flush=True)

    static_mask = None
    if args.mask_threshold > 0:
        cube_frames = np.load(Path(args.series_dir) / "residual-cube.npz")["cube"]
        probe = residuals[0][residuals.shape[1] // 4: 3 * residuals.shape[1] // 4,
                             residuals.shape[2] // 4: 3 * residuals.shape[2] // 4]
        noise0 = float(np.median(np.abs(probe - np.median(probe))) * 1.4826)
        static_mask = static_source_mask(cube_frames, noise0, threshold_noise=args.mask_threshold)
        print(f"static-source mask: {100 * (1 - static_mask.mean()):.1f}% pixels masked", flush=True)
    numerator, inverse_variance, weights, scales = prepare_decam_frames(
        residuals, filter_sigma=args.filter_sigma, static_mask=static_mask,
    )
    print("per-frame noise scales:", np.round(scales, 3).tolist(), flush=True)

    vxs = np.arange(args.vx_min, args.vx_max, args.v_step)
    vys = np.arange(args.vy_min, args.vy_max, args.v_step)
    vxg, vyg = np.meshgrid(vxs, vys)
    vxs_flat = np.ascontiguousarray(vxg.ravel())
    vys_flat = np.ascontiguousarray(vyg.ravel())
    nt = numerator.shape[0]
    dx_offsets = np.zeros((nt, len(vxs_flat)))
    dy_offsets = np.zeros((nt, len(vxs_flat)))
    print(f"velocity grid: {len(vxs_flat)} vectors, scanning...", flush=True)

    import time
    started = time.time()
    if args.cpu:
        scan = mf.scan_exact_matched_velocities(numerator, inverse_variance, weights, tau, vxs_flat, vys_flat, dx_offsets, dy_offsets, args.margin)
    else:
        scan = mf.scan_exact_matched_velocities_gpu(numerator, inverse_variance, weights, tau, vxs_flat, vys_flat, dx_offsets, dy_offsets, args.margin)
    elapsed = time.time() - started
    print(f"scan done in {elapsed:.1f}s", flush=True)

    order = np.argsort(-scan[:, 0])[:10]
    print("top candidates:")
    for oi in order:
        print(f"  snr {scan[oi, 0]:.1f} at vx={vxs_flat[oi]:.0f} vy={vys_flat[oi]:.0f} pos ({scan[oi, 1]:.0f},{scan[oi, 2]:.0f}) cov {scan[oi, 5]:.2f}")
    out = args.out or Path(args.series_dir) / "scan-result.json"
    result = {
        "top": [{
            "snr": float(scan[oi, 0]), "vx": float(vxs_flat[oi]), "vy": float(vys_flat[oi]),
            "x": float(scan[oi, 1]), "y": float(scan[oi, 2]), "coverage": float(scan[oi, 5]),
        } for oi in order],
        "scan_seconds": elapsed,
        "noise_scales": scales.tolist(),
        "injection": None if args.inject_vx is None else {
            "vx": args.inject_vx, "vy": args.inject_vy, "flux": args.inject_flux,
        },
    }
    out.write_text(json.dumps(result, indent=1))
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
