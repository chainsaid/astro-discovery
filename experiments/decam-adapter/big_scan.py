"""Large-format dense-night scan: detect slow movers in big cutouts.

Detection philosophy: dense intra-night stacking with z-capped robust
statistic; artifact rejection by (a) generous static+extended masking,
(b) post-scan chi2 consistency veto per candidate track.
"""
import sys, time, json
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scan_series import (load_series, frame_times_days, prepare_decam_frames,
                         static_source_mask, bilinear_sample)
from scan_robust import scan_robust_gpu
from validate_window import make_grid


def chi2_along_track(num, ivar, tau, x, y, vx, vy):
    """Per-frame z values along a candidate track; chi2 of the z distribution
    against the mean — a real mover has consistent flux across frames, an
    artifact spiking in one frame does not."""
    zs = []
    for i in range(num.shape[0]):
        n = bilinear_sample(num[i], x + vx * tau[i], y + vy * tau[i])
        v = bilinear_sample(ivar[i], x + vx * tau[i], y + vy * tau[i])
        if v > 0 and np.isfinite(n):
            zs.append(n / np.sqrt(v))
    zs = np.array(zs)
    if len(zs) < 4:
        return np.nan, zs
    return float(np.sum((zs - zs.mean()) ** 2) / max(len(zs) - 1, 1)), zs


def dedupe_hits(red, vxf, vyf, snr_min, radius=8, vtolerance=2.0):
    order = np.argsort(-red[:, 0])
    taken = []
    for oi in order:
        if red[oi][0] < snr_min:
            break
        x, y = red[oi][4], red[oi][5]
        if any(np.hypot(x - tx, y - ty) < radius and abs(vxf[oi] - tvx) < vtolerance
               and abs(vyf[oi] - tvy) < vtolerance for tx, ty, tvx, tvy in taken):
            continue
        taken.append((x, y, vxf[oi], vyf[oi]))
        yield {"snr": float(red[oi][0]), "x": float(x), "y": float(y),
               "vx": float(vxf[oi]), "vy": float(vyf[oi]), "idx": int(oi)}


def run_big_scan(series, snr_min=6.0, min_frames=10, zcap=5.0, step=0.5,
                 vxrange=40, vyrange=40, max_hits=200):
    series = Path(series)
    residuals, metas, band = load_series(series)
    cube_data = np.load(series / "residual-cube.npz")
    cube = cube_data["cube"] if "cube" in cube_data else np.nanmedian(residuals, axis=0)
    tau, ref = frame_times_days(metas)
    static = static_source_mask(cube, 0.2, dilate=10)
    print(f"{series.name}: {residuals.shape[0]} frames {residuals.shape[1]}x{residuals.shape[2]}px, "
          f"mask {100 * (1 - static.mean()):.1f}%", flush=True)
    num, ivar, w, scales = prepare_decam_frames(residuals, static_mask=static)
    # dual grid: slow distant movers (fine step, +-40 px/day) plus fast
    # main-belt movers (coarse step sufficient: velocity resolution over the
    # short night baseline is intrinsically poor, coherence only needs
    # step x half-baseline < 1px)
    slow_x, slow_y = make_grid(-vxrange, vxrange, -vyrange, vyrange, step)
    fast_x, fast_y = make_grid(-5000, 5000, -1500, 1500, 25.0)
    vxf = np.concatenate([slow_x, fast_x])
    vyf = np.concatenate([slow_y, fast_y])
    t0 = time.time()
    red = scan_robust_gpu(num, ivar, w, tau, vxf, vyf, margin=8, min_frames=min_frames, zcap=zcap)
    dt = time.time() - t0
    print(f"scan {dt:.0f}s over {len(vxf)} velocities", flush=True)
    hits = []
    for h in dedupe_hits(red, vxf, vyf, snr_min):
        chi2, zs = chi2_along_track(num, ivar, tau, h["x"], h["y"], h["vx"], h["vy"])
        h["chi2"] = chi2
        h["z_per_frame"] = np.round(zs, 2).tolist()
        hits.append(h)
        if len(hits) >= max_hits:
            break
    out = series / "scan-hits.json"
    out.write_text(json.dumps({"hits": hits, "scan_seconds": dt,
                               "noise_scales": np.round(scales, 3).tolist()}, indent=1))
    print(f"{len(hits)} hits above {snr_min} -> {out}", flush=True)
    nclean = sum(1 for h in hits if h["chi2"] < 5)
    print(f"chi2<5 consistent: {nclean}", flush=True)
    return hits


if __name__ == "__main__":
    run_big_scan(Path.home() / "big-121020")
