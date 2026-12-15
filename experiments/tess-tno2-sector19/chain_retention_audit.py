"""Chain-retention audit: does the production consistency filter kill true objects?

Design: inject a moving source at truth (x, y, vx, vy), then evaluate the
production matched_random_path_calibration + paper_consistency_verdict AT THE
TRUTH PARAMETERS. This isolates filter retention cleanly — no scan needed,
so each trial is seconds. Failure decomposition by check.
"""
import json
import sys
from pathlib import Path

import numpy as np

import blind_search
from injection_recovery import inject_moving_source
from gaia_pilot import load_residuals, quality_bins
from matched_filter_scan import (
    prepare_matched_filter_frames,
    matched_random_path_calibration,
    paper_consistency_verdict,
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

# production grid setup for offsets/distances
shape = residuals.shape[1:]
geometry = blind_search.parallax_geometry(
    wcs, reference_epoch, shape, observer_position_at=ephemeris.position_equatorial,
    fit_offsets=tau, fit_weights=np.ones(len(tau)),
)
scale = blind_search.pixel_scale_deg(wcs, shape)
vxs_all, vys_all = blind_search.oriented_velocity_grid(
    geometry["parallax_direction_px_day"], 1.0, 6.0, 30.0, 0.04,
)
domain = blind_search.cone_domain(vxs_all, vys_all, geometry["parallax_direction_px_day"], 1.0, 6.0, 30.0)
idx = np.flatnonzero(domain)
vxs = np.ascontiguousarray(vxs_all[idx])
vys = np.ascontiguousarray(vys_all[idx])
speeds = np.hypot(vxs, vys)
distances = np.array([blind_search.circular_distance_from_speed(s, scale) for s in speeds])
observer_path = blind_search.SectorObserverPath(
    wcs, reference_epoch, shape, tau, np.ones(len(tau)),
    observer_position_at=ephemeris.position_equatorial,
)
dx_offsets, dy_offsets = observer_path.trial_offsets(tau, distances)

positions = [(48, 42), (52, 36), (45, 55)]
velocities = [(-2.70, 0.0), (-2.10, -0.06), (-1.50, 0.12)]
fluxes = [0.8, 1.5, 3.0]
rows = []
for x0, y0 in positions:
    for vx, vy in velocities:
        for flux in fluxes:
            injected = inject_moving_source(residuals, tau, x0, y0, vx, vy, flux)
            numerator, inverse_variance, weights, noise_scale, _ = prepare_matched_filter_frames(injected, tm)
            candidate = {"x": x0, "y": y0, "vx": vx, "vy": vy, "rank": 1}
            cal = matched_random_path_calibration(
                candidate, numerator, inverse_variance, weights, tau, vxs, vys,
                dx_offsets, dy_offsets, noise_scale_factor=1.0, use_gpu=True,
            )
            verdict = paper_consistency_verdict(cal)
            fixed = cal.get("fixed_trial", {})
            rows.append({
                "x": x0, "y": y0, "vx": vx, "vy": vy, "flux": flux,
                "passed": verdict["passed"],
                "checks": verdict["checks"],
                "calibrated_snr": fixed.get("calibrated_matched_filter_snr"),
                "flux_chi2_per_dof": fixed.get("segments", {}).get("flux_chi2_per_dof"),
                "without_strongest_fraction": fixed.get("segments", {}).get("without_strongest_fraction_of_full"),
                "measured_segments": fixed.get("segments", {}).get("measured_count"),
            })
            print(f"x{x0} y{y0} vx{vx} flux{flux}: passed={verdict['passed']} snr={rows[-1]['calibrated_snr']}", flush=True)

summary = {}
for flux in fluxes:
    sub = [r for r in rows if r["flux"] == flux]
    passed = sum(1 for r in sub if r["passed"])
    fail_modes = {}
    for r in sub:
        if not r["passed"]:
            for k, v in r["checks"].items():
                if not v:
                    fail_modes[k] = fail_modes.get(k, 0) + 1
    summary[str(flux)] = {"n": len(sub), "passed": passed, "retention": passed / len(sub), "fail_modes": fail_modes}
result = {"schema": "chain-retention-audit-v1", "field": str(fits), "summary": summary, "rows": rows}
out_path.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
print(json.dumps(summary, indent=1))
