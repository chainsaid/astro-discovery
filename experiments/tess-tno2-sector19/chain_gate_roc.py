"""ROC for the consistency gate: true-object retention vs noise pass rate.

Noise side: calibrate the top null-scan candidates (no injection) of the same
field. Signal side: injected-truth calibrations from chain_retention_audit rows.
Vary flux_chi2_per_dof threshold; measure both pass rates.
"""
import json
import sys
from pathlib import Path

import numpy as np

import blind_search
from injection_recovery import scan_injection
from blind_search import physical_domain, velocity_grid
from gaia_pilot import load_residuals, quality_bins
from matched_filter_scan import (
    prepare_matched_filter_frames,
    matched_random_path_calibration,
)
from tess_ephemeris import TessEphemeris

fits, gaia, resid, eph_cache, out_path = map(Path, sys.argv[1:6])

source, wcs, meta, residuals, coefficients = load_residuals(fits, gaia, resid)
use_bins, _ = quality_bins(residuals, coefficients)
residuals = residuals[use_bins]
tm = source.time[use_bins]
reference_epoch = float(np.median(source.time))
tau = tm - reference_epoch
reference_jd = reference_epoch + 2457000.0
half_span = float(np.max(np.abs(tau)) + 1.0)
ephemeris = TessEphemeris.load(reference_jd - half_span, reference_jd + half_span, cache_dir=eph_cache)
shape = residuals.shape[1:]
geometry = blind_search.parallax_geometry(
    wcs, reference_epoch, shape, observer_position_at=ephemeris.position_equatorial,
    fit_offsets=tau, fit_weights=np.ones(len(tau)),
)
scale = blind_search.pixel_scale_deg(wcs, shape)
vxs_all, vys_all = blind_search.oriented_velocity_grid(geometry["parallax_direction_px_day"], 1.0, 6.0, 30.0, 0.04)
domain = blind_search.cone_domain(vxs_all, vys_all, geometry["parallax_direction_px_day"], 1.0, 6.0, 30.0)
idx = np.flatnonzero(domain)
vxs = np.ascontiguousarray(vxs_all[idx])
vys = np.ascontiguousarray(vys_all[idx])
speeds = np.hypot(vxs, vys)
distances = np.array([blind_search.circular_distance_from_speed(s, scale) for s in speeds])
observer_path = blind_search.SectorObserverPath(wcs, reference_epoch, shape, tau, np.ones(len(tau)), observer_position_at=ephemeris.position_equatorial)
dx_offsets, dy_offsets = observer_path.trial_offsets(tau, distances)

# noise candidates from the null scan (no injection)
grid_vxs, grid_vys = velocity_grid(-3.0, 3.0, 0.03, -0.75, 0.75, 0.03)
dom2 = physical_domain(grid_vxs, grid_vys)
idx2 = np.flatnonzero(dom2)
svx = np.ascontiguousarray(grid_vxs[idx2])
svy = np.ascontiguousarray(grid_vys[idx2])
null_cands = scan_injection(residuals, tm, svx, svy, 8, reference_epoch)[:8]
numerator, inverse_variance, weights, noise_scale, _ = prepare_matched_filter_frames(residuals, tm)
noise_rows = []
for c in null_cands:
    cand = {"x": c["x"], "y": c["y"], "vx": c["vx"], "vy": c["vy"], "rank": 1}
    cal = matched_random_path_calibration(cand, numerator, inverse_variance, weights, tau, vxs, vys, dx_offsets, dy_offsets, noise_scale_factor=1.0, use_gpu=True)
    fixed = cal.get("fixed_trial", {})
    noise_rows.append({
        "x": c["x"], "y": c["y"], "vx": c["vx"], "vy": c["vy"],
        "calibrated_snr": fixed.get("calibrated_matched_filter_snr"),
        "flux_chi2_per_dof": fixed.get("segments", {}).get("flux_chi2_per_dof"),
        "without_strongest_fraction": fixed.get("segments", {}).get("without_strongest_fraction_of_full"),
        "measured_segments": fixed.get("segments", {}).get("measured_count"),
    })
    print("noise cand chi2", noise_rows[-1]["flux_chi2_per_dof"], "snr", noise_rows[-1]["calibrated_snr"], flush=True)

# signal rows from the audit artifact
audit = json.loads(Path("artifacts/chain-retention-audit.json").read_text())
sig_rows = audit["rows"]

thresholds = [2.5, 4.0, 6.0, 10.0, 20.0, 1e9]
roc = []
for th in thresholds:
    def passes(row):
        chi2 = row.get("flux_chi2_per_dof")
        frac = row.get("without_strongest_fraction")
        snr = row.get("calibrated_snr")
        meas = row.get("measured_segments", 0)
        return (snr is not None and snr >= 7.0 and meas >= 4 and chi2 is not None and chi2 < th and frac is not None and frac >= 0.6)
    for flux in ("0.8", "1.5", "3.0"):
        sig = [r for r in sig_rows if str(r["flux"]) == flux]
        noise_pass = sum(1 for r in noise_rows if passes(r)) / max(len(noise_rows), 1)
        sig_pass = sum(1 for r in sig if passes(r)) / max(len(sig), 1)
        roc.append({"chi2_threshold": th, "flux": flux, "signal_retention": sig_pass, "noise_pass_rate": noise_pass, "n_noise": len(noise_rows), "n_signal": len(sig)})

result = {"schema": "chain-gate-roc-v1", "field": str(fits), "roc": roc, "noise_rows": noise_rows}
out_path.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
print(json.dumps(roc, indent=1)[:1200])
