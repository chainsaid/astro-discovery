"""End-to-end window-scan validation: noise floor + injection recovery."""
import sys, json, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from window_scan import load_window, window_tau, prepare_window
from scan_robust import scan_robust_gpu


def make_grid(vxmin, vxmax, vymin, vymax, step):
    vxs = np.arange(vxmin, vxmax, step)
    vys = np.arange(vymin, vymax, step)
    vxg, vyg = np.meshgrid(vxs, vys)
    return np.ascontiguousarray(vxg.ravel()), np.ascontiguousarray(vyg.ravel())


def top_rows(red, vxf, vyf, n=4):
    out = []
    for oi in np.argsort(-red[:, 0])[:n]:
        out.append({"snr": float(red[oi][0]), "x": float(red[oi][4]), "y": float(red[oi][5]),
                    "vx": float(vxf[oi]), "vy": float(vyf[oi])})
    return out


def run(series, date_min, date_max, inject=None, step=0.4, vxrange=40, vyrange=20):
    residuals, cube, metas, band, all_residuals = load_window(series, date_min, date_max)
    tau, ref = window_tau(metas)
    print(f"window {date_min}..{date_max}: {residuals.shape[0]} frames ({band}), tau {np.round(tau, 2)}")
    if inject:
        x0, y0, vx_i, vy_i, flux, sigma = inject["x"], inject["y"], inject["vx"], inject["vy"], inject["flux"], 2.2
        nt, ny, nx = residuals.shape
        yy, xx = np.mgrid[0:ny, 0:nx]
        res2 = residuals.copy()
        for i in range(nt):
            cx = x0 + vx_i * tau[i]; cy = y0 + vy_i * tau[i]
            amp = flux / (2 * np.pi * sigma ** 2)
            res2[i] = res2[i] + amp * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
        residuals = res2
    (num, ivar, w, scales), mask = prepare_window(residuals, cube, all_residuals)
    print("noise scales:", np.round(scales, 3).tolist(), f"mask {100*(1-mask.mean()):.1f}%")
    vxf, vyf = make_grid(-vxrange, vxrange, -vyrange, vyrange, step)
    print(f"grid {len(vxf)} vectors")
    t0 = time.time()
    red = scan_robust_gpu(num, ivar, w, tau, vxf, vyf, margin=8)
    dt = time.time() - t0
    tops = top_rows(red, vxf, vyf)
    print(f"scan {dt:.0f}s, top rows:")
    for t in tops:
        print(f"  robust {t['snr']:.1f} pos({t['x']:.0f},{t['y']:.0f}) v({t['vx']:.2f},{t['vy']:.2f})")
    if inject:
        best = tops[0]
        perr = np.hypot(best["x"] - inject["x"], best["y"] - inject["y"])
        verr = np.hypot(best["vx"] - inject["vx"], best["vy"] - inject["vy"])
        print(f"injection truth pos({inject['x']},{inject['y']}) v({inject['vx']},{inject['vy']}): pos_err {perr:.1f}px vel_err {verr:.2f}px/day")
    return {"tops": tops, "scales": scales.tolist(), "scan_seconds": dt}


if __name__ == "__main__":
    series = Path.home() / "dc295-win"
    out = {}
    print("=== noise floor ===")
    out["noise"] = run(series, "2023-02-04", "2023-02-11")
    print("=== injection ===")
    out["injection"] = run(series, "2023-02-04", "2023-02-11",
                           inject={"x": 300.0, "y": 300.0, "vx": -15.0, "vy": 5.0, "flux": 1.5})
    (series / "window-validation.json").write_text(json.dumps(out, indent=1))
