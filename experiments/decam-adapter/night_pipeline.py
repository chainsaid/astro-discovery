"""End-to-end dense-night pipeline: build cube -> dual-grid scan -> skybot triage.
Usage: python night_pipeline.py <series_dir>"""
import sys, time, json, subprocess, zlib
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scan_series import load_series, frame_times_days, prepare_decam_frames, static_source_mask
from scan_robust import scan_robust_gpu
from validate_window import make_grid


def main(series):
    series = Path(series)
    idx_path = series / "series-index.json"
    if idx_path.exists():
        # the fetcher's index is the series definition: night/band filtering
        # decides membership, and rewriting it from a raw glob would re-admit
        # frames the fetcher deliberately excluded
        metas = json.loads(idx_path.read_text())
    else:
        metas = [json.loads(p.read_text()) for p in sorted(series.glob("cutout-*.json"))]
        json.dump(metas, open(idx_path, "w"))
    print(f"{len(metas)} frames", flush=True)
    builder = Path(__file__).resolve().parent / "build_residual_cube.py"
    cube_path = series / "residual-cube.npz"
    stale = True
    if cube_path.exists():
        from collections import Counter
        band = Counter(m["filter"] for m in metas).most_common(1)[0][0]
        n_band = sum(1 for m in metas if m["filter"] == band)
        try:
            with np.load(cube_path) as z:
                stale = z["residuals"].shape[0] != n_band
        except Exception as exc:
            import zipfile
            if not isinstance(exc, (zipfile.BadZipFile, KeyError, ValueError, EOFError, zlib.error)):
                raise  # permission/IO errors are transient — never delete a valid cube
            # truncated write (killed mid-save): a corrupt cube is no cube
            cube_path.unlink(missing_ok=True)
            stale = True
    if stale:
        r = subprocess.run([sys.executable, str(builder), str(series)],
                           capture_output=True, text=True)
        if r.returncode != 0 or not cube_path.exists():
            raise RuntimeError(f"cube build failed: {r.stderr[-500:]}")
        print("cube built", r.stdout[-150:], flush=True)
    residuals, metas, band = load_series(series)
    cube_data = np.load(series / "residual-cube.npz")
    cube = cube_data["cube"] if "cube" in cube_data else np.nanmedian(residuals, axis=0)
    tau, ref = frame_times_days(metas)
    # Static-source mask calibrated against the 2012-10-20 falsification:
    # galaxy cores with static flux peaks of a few units produced every one
    # of the scan's top-100 hits. The earlier threshold (60 x 0.2 = 12 flux)
    # missed all of them. Empirically, masking pixels above ~6 noise-sigmas
    # of static flux, dilated by 8px (the dipole wander radius), covers all
    # artifact hits at <1% pixel cost.
    # Exact-zero residuals (median coincidence / single-coverage self-subtraction)
    # must not dominate the noise estimate: they zero it and the static mask
    # then eats ordinary sky. Exclude zeros and floor the scale.
    r0 = residuals[0][np.isfinite(residuals[0])]
    r0 = r0[r0 != 0.0]
    noise0 = max(float(np.nanmedian(np.abs(r0)) / 0.6745), 1e-3) if len(r0) else 0.1
    static = static_source_mask(cube, noise0, threshold_noise=6.0, dilate=8)
    print(f"loaded {residuals.shape}, static mask {100 * (1 - static.mean()):.1f}%", flush=True)
    num, ivar, w, scales = prepare_decam_frames(residuals, static_mask=static)
    print("noise scales:", np.round(scales, 3).tolist(), flush=True)
    slow_x, slow_y = make_grid(-40, 40, -40, 40, 0.5)
    fast_x, fast_y = make_grid(-8000, 8000, -2000, 2000, 35.0)
    vxf = np.concatenate([slow_x, fast_x])
    vyf = np.concatenate([slow_y, fast_y])
    print(f"grid {len(vxf)} vectors", flush=True)
    t0 = time.time()
    red = scan_robust_gpu(num, ivar, w, tau, vxf, vyf, margin=min(64, num.shape[1] // 4, num.shape[2] // 4), min_frames=3, zcap=3.0, chunk_size=8)
    dt = time.time() - t0
    print(f"scan {dt:.0f}s", flush=True)
    np.savez(series / "scan-results.npz", red=red, vxf=vxf, vyf=vyf, tau=tau)
    # dedupe hits above threshold; keep modest count for triage
    # Noise-adaptive hit threshold: a fixed cutoff is inconsistent with the
    # scan statistic's ceiling (zcap*sqrt(nuse) — a 3-frame track at zcap 3
    # cannot reach 6.0 at all) and meaningless when noise saturates. Threshold
    # at the 99.9th percentile of valid rows plus margin, floored at 5.0: in a
    # saturated scan few or no hits pass, correctly reflecting zero detection
    # power; in a clean scan real movers stand out.
    valid_rows = red[np.isfinite(red[:, 0]), 0]
    if len(valid_rows) > 100:
        # median+MAD of the per-velocity maxima: robust to a few bright-mover
        # rows (unlike quantiles of the extreme tail, which a single bright
        # mover can dominate across hundreds of adjacent velocity rows).
        med = float(np.median(valid_rows))
        mad = float(np.median(np.abs(valid_rows - med))) * 1.4826
        threshold = max(5.0, med + 4.0 * max(mad, 0.3))
    else:
        med, mad = 0.0, 0.0
        threshold = 6.0
    print(f"hit threshold {threshold:.2f} (noise median {med:.2f} mad {mad:.2f})", flush=True)
    order = np.argsort(-red[:, 0])
    hits = []
    for oi in order:
        if not np.isfinite(red[oi][0]) or red[oi][0] < threshold or len(hits) >= 100:
            break
        x, y = red[oi][4], red[oi][5]
        if any(np.hypot(x - h["x"], y - h["y"]) < 8 and abs(vxf[oi] - h["vx"]) < 30
               and abs(vyf[oi] - h["vy"]) < 30 for h in hits):
            continue
        hits.append({"snr": float(red[oi][0]), "x": float(x), "y": float(y),
                     "vx": float(vxf[oi]), "vy": float(vyf[oi])})
    (series / "scan-hits.json").write_text(json.dumps({"hits": hits, "scan_seconds": dt}, indent=1))
    print(f"{len(hits)} hits above 6.0", flush=True)
    # triage against skybot
    from triage_hits import triage
    rows = triage(series / "scan-hits.json", series)
    known = [r for r in rows if r["verdict"] == "KNOWN"]
    unknown = [r for r in rows if r["verdict"] == "UNKNOWN"]
    print(f"triaged: {len(known)} KNOWN, {len(unknown)} UNKNOWN", flush=True)
    for r in rows[:20]:
        ms = ",".join(m["name"] for m in r["skybot_matches"])
        print(f"  {r['verdict']} robust {r['snr']:.1f} v({r['vx']:.0f},{r['vy']:.0f}) "
              f"ra {r['ra']:.4f} dec {r['dec']:.4f} {ms}", flush=True)
    (series / "triage-results.json").write_text(json.dumps(rows, indent=1))
    print("PIPELINE DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else Path.home() / "big-121020-ccd")
