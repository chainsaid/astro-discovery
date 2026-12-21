"""Driver test: robust scan of a DECam night series, noise and injection."""
import sys, json, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scan_series import load_series, frame_times_days, prepare_decam_frames, static_source_mask, track_consistency
from scan_robust import scan_robust_gpu
from scipy.ndimage import binary_dilation

def prepare(series_dir, clip_sigma=8.0):
    residuals, metas, band = load_series(series_dir)
    tau, ref = frame_times_days(metas)
    cube = np.load(Path(series_dir) / "residual-cube.npz")["cube"]
    probe = residuals[0][128:384, 128:384]
    noise0 = float(np.median(np.abs(probe - np.median(probe))) * 1.4826)
    mask = static_source_mask(cube, noise0, threshold_noise=60.0)
    mar = np.nanmean(np.abs(residuals), axis=0)
    artifact = binary_dilation(mar > 2.0 * np.nanmedian(mar), iterations=2)
    mask &= ~artifact
    num, ivar, w, scales = prepare_decam_frames(residuals, static_mask=mask, clip_sigma=clip_sigma)
    return num, ivar, w, tau, residuals, scales

def grid(vxmin, vxmax, vymin, vymax, step):
    vxs = np.arange(vxmin, vxmax, step)
    vys = np.arange(vymin, vymax, step)
    vxg, vyg = np.meshgrid(vxs, vys)
    return np.ascontiguousarray(vxg.ravel()), np.ascontiguousarray(vyg.ravel())

def report(red, vxs, vys, label, top=6):
    order = np.argsort(-red[:, 0])
    print(f"[{label}] top robust-snr rows:")
    for oi in order[:top]:
        r = red[oi]
        print(f"  robust {r[0]:.1f} full {r[1]:.1f} worstdev {r[2]:.1f} pos({r[4]:.0f},{r[5]:.0f}) v({vxs[oi]:.0f},{vys[oi]:.0f}) cov {r[3]:.2f}")
    return order

if __name__ == "__main__":
    series = Path.home() / "decam-night-121020"
    num, ivar, w, tau, residuals, scales = prepare(series)
    vxs, vys = grid(-300, 300, -100, 100, 4)
    print(f"grid {len(vxs)} vectors")
    t0 = time.time()
    red = scan_robust_gpu(num, ivar, w, tau, vxs, vys, margin=8)
    print(f"robust scan done in {time.time()-t0:.1f}s")
    report(red, vxs, vys, "noise")
    np.save(Path.home() / "decam-night-121020/robust-noise.npy", red)
