"""Sensitivity floor calibration: injected-mover recovery vs flux."""
import sys, time, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from scan_series import load_series, frame_times_days, prepare_decam_frames, static_source_mask
from scan_robust import scan_robust_gpu
from robust_scan_test import grid
from scipy.ndimage import binary_dilation

def run_trial(residuals_base, cube, tau, flux, vx_i, vy_i, x0, y0, sigma=2.2, seed_shift=0):
    nt, ny, nx = residuals_base.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    res2 = residuals_base.copy()
    for i in range(nt):
        cx = x0 + vx_i * tau[i]; cy = y0 + vy_i * tau[i]
        amp = flux / (2 * np.pi * sigma ** 2)
        res2[i] = res2[i] + amp * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
    probe = res2[0][128:384, 128:384]
    noise0 = float(np.median(np.abs(probe - np.median(probe))) * 1.4826)
    mask = static_source_mask(cube, noise0, threshold_noise=60.0)
    mar = np.nanmean(np.abs(res2), axis=0)
    mask &= ~binary_dilation(mar > 2.0 * np.nanmedian(mar), iterations=2)
    num, ivar, w, scales = prepare_decam_frames(res2, static_mask=mask)
    vxs, vys = grid(-300, 300, -100, 100, 4)
    red = scan_robust_gpu(num, ivar, w, tau, vxs, vys, margin=8)
    # rank of the correct-velocity correct-position detection
    best = np.argmax(red[:, 0])
    bx, by = red[best][4], red[best][5]
    bvx, bvy = vxs[best], vys[best]
    pos_err = np.hypot(bx - x0, by - y0)
    vel_err = np.hypot(bvx - vx_i, bvy - vy_i)
    return {"flux": flux, "snr": float(red[best][0]), "pos_err": float(pos_err),
            "vel_err": float(vel_err), "det_pos": [float(bx), float(by)], "det_vel": [float(bvx), float(bvy)]}

if __name__ == "__main__":
    series = Path.home() / "decam-night-121020"
    residuals, metas, band = load_series(series)
    tau, ref = frame_times_days(metas)
    cube = np.load(series / "residual-cube.npz")["cube"]
    rng = np.random.default_rng(11)
    results = []
    for flux in [2.0, 1.0, 0.7, 0.5, 0.3]:
        for trial in range(3):
            x0 = rng.uniform(200, 320); y0 = rng.uniform(200, 320)
            vx_i = rng.uniform(-250, -60); vy_i = rng.uniform(-60, 60)
            r = run_trial(residuals, cube, tau, flux, vx_i, vy_i, x0, y0)
            r["trial"] = trial
            r["truth"] = [x0, y0, vx_i, vy_i]
            results.append(r)
            print(f"flux {flux} trial {trial}: snr {r['snr']:.1f} pos_err {r['pos_err']:.1f} vel_err {r['vel_err']:.0f}", flush=True)
    out = Path.home() / "decam-night-121020/sensitivity-ladder.json"
    out.write_text(json.dumps(results, indent=1))
    print("wrote", out)
