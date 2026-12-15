"""Validate sub-grid velocity refinement against injection truth."""
import json
import sys
from pathlib import Path

import numpy as np

from injection_recovery import inject_moving_source, scan_injection, best_injection_match
from blind_search import physical_domain, velocity_grid
from gaia_pilot import load_residuals, quality_bins
from velocity_refinement import fine_scan, refine_velocity_cube

fits = Path(sys.argv[1])
gaia = Path(sys.argv[2])
resid = Path(sys.argv[3])
out_path = Path(sys.argv[4])

source, wcs, meta, residuals, coefficients = load_residuals(fits, gaia, resid)
use_bins, _ = quality_bins(residuals, coefficients)
residuals = residuals[use_bins]
tm = source.time[use_bins]
reference_epoch = float(np.median(source.time))
tau = tm - reference_epoch

grid_vxs, grid_vys = velocity_grid(-3.0, 3.0, 0.03, -0.75, 0.75, 0.03)
domain = physical_domain(grid_vxs, grid_vys)
idx = np.flatnonzero(domain)
vxs = np.ascontiguousarray(grid_vxs[idx])
vys = np.ascontiguousarray(grid_vys[idx])
margin = 8

positions = [(48, 42), (52, 36), (45, 55)]
velocities = [(-2.715, 0.008), (-2.088, -0.055), (-1.523, 0.117)]
fluxes = [0.8, 1.5, 3.0]
rows = []
for x0, y0 in positions:
    for vx, vy in velocities:
        for flux in fluxes:
            truth = {"x": x0, "y": y0, "vx": vx, "vy": vy}
            injected = inject_moving_source(residuals, tau, x0, y0, vx, vy, flux)
            candidates = scan_injection(injected, tm, vxs, vys, margin, reference_epoch)
            match, _ = best_injection_match(candidates, truth)
            rec = {"x": x0, "y": y0, "vx": vx, "vy": vy, "flux": flux}
            if match is not None:
                rec["coarse_err"] = float(np.hypot(match["vx"] - vx, match["vy"] - vy))
                # refine around the coarse peak
                fx, fy, out = fine_scan(injected, tm, match["vx"], match["vy"], margin, reference_epoch)
                ref = refine_velocity_cube(fx, fy, out, 0.008)
                rec["refined_err"] = float(np.hypot(ref["vx"] - vx, ref["vy"] - vy))
            else:
                rec["coarse_err"] = None
                rec["refined_err"] = None
            rows.append(rec)
            print(f"x{x0} y{y0} vx{vx} flux{flux}: coarse={rec['coarse_err']} refined={rec['refined_err']}", flush=True)

import statistics
summary = {}
for flux in fluxes:
    sub = [r for r in rows if r["flux"] == flux and r["coarse_err"] is not None]
    if sub:
        ce = [r["coarse_err"] for r in sub]
        re_ = [r["refined_err"] for r in sub]
        summary[str(flux)] = {
            "n": len(sub),
            "coarse_median": statistics.median(ce),
            "coarse_p90": sorted(ce)[int(0.9 * (len(ce) - 1))],
            "refined_median": statistics.median(re_),
            "refined_p90": sorted(re_)[int(0.9 * (len(re_) - 1))],
        }
result = {"schema": "velocity-refinement-validation", "summary": summary, "rows": rows}
out_path.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
print(json.dumps(summary, indent=1))
