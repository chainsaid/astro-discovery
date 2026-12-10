"""Scan-level time-scramble false-alarm diagnostic for blind velocity scans."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from blind_search import (
    json_ready,
    physical_domain,
    prepare_search_frames,
    scan_velocities,
    summarize_scan,
    velocity_grid,
)
from gaia_pilot import load_residuals, quality_bins


def scan_max(scan_out):
    finite = np.isfinite(scan_out[:, 0])
    if not np.count_nonzero(finite):
        return None
    return float(np.max(scan_out[finite, 0]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("fits", type=Path)
    parser.add_argument("--gaia-cache", type=Path, required=True)
    parser.add_argument("--residual-cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("false-alarm-results"))
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--margin", type=int, default=8)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--save-control-candidates", action="store_true")
    args = parser.parse_args()

    started = time.time()
    source, wcs, meta, residuals, coefficients = load_residuals(
        args.fits, args.gaia_cache, args.residual_cache
    )
    use_bins, rejection_meta = quality_bins(residuals, coefficients)
    tm = source.time[use_bins]
    data, weights, _ = prepare_search_frames(residuals[use_bins], tm)
    tau = tm - float(np.median(source.time))

    grid_vxs, grid_vys = velocity_grid(-3.0, 3.0, 0.03, -0.75, 0.75, 0.03)
    domain = physical_domain(grid_vxs, grid_vys)
    domain_index = np.flatnonzero(domain)
    vxs = np.ascontiguousarray(grid_vxs[domain_index])
    vys = np.ascontiguousarray(grid_vys[domain_index])

    forward = scan_velocities(data, weights, tau, vxs, vys, args.margin)
    forward_max = scan_max(forward)
    rng = np.random.default_rng(args.seed)
    control_maxima = []
    control_candidates = []
    for trial in range(args.trials):
        scrambled_tau = np.ascontiguousarray(tau[rng.permutation(len(tau))])
        control = scan_velocities(data, weights, scrambled_tau, vxs, vys, args.margin)
        control_maxima.append(scan_max(control))
        if args.save_control_candidates:
            full_domain = np.ones(len(vxs), dtype=bool)
            control_candidates.append(
                summarize_scan(control, vxs, vys, full_domain)["clustered_candidates"]
            )
        if (trial + 1) % 10 == 0:
            print(f"scrambled scans: {trial + 1}/{args.trials}", flush=True)
    finite_controls = np.array([x for x in control_maxima if x is not None], dtype=float)
    exceedances = int(np.count_nonzero(finite_controls >= forward_max))
    result = {
        "mode": "scan-level scrambled-time false-alarm diagnostic",
        "limitation": "Scrambling frame timestamps preserves frames, weights, and the cadence multiset but destroys true temporal coherence. The resulting maxima are a diagnostic for scan-level noise/systematic false positives, not a formal false-alarm probability.",
        "velocity_trials_per_scan": int(len(vxs)),
        "scrambled_scan_count": int(len(finite_controls)),
        "forward_scan_max_z": forward_max,
        "control_max_z": float(np.max(finite_controls)),
        "control_median_z": float(np.median(finite_controls)),
        "control_p90_z": float(np.quantile(finite_controls, 0.9)),
        "control_p99_z": float(np.quantile(finite_controls, 0.99)),
        "control_exceedances_ge_forward": exceedances,
        "empirical_exceedance_rate": float((exceedances + 1) / (len(finite_controls) + 1)),
        "control_maxima": [float(x) for x in finite_controls],
        "control_candidates": control_candidates,
        "reference_epoch_btjd": float(np.median(source.time)),
        "elapsed_seconds": float(time.time() - started),
        **rejection_meta,
        **meta,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "false-alarm-metrics.json").write_text(
        json.dumps(json_ready(result), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(json_ready({k: result[k] for k in [
        "forward_scan_max_z", "control_median_z", "control_p90_z", "control_p99_z",
        "control_max_z", "control_exceedances_ge_forward", "empirical_exceedance_rate"
    ]}), indent=2), flush=True)


if __name__ == "__main__":
    main()
