"""Repeated scrambled-time controls for the curve-aware blind scan."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import blind_search
from gaia_pilot import load_residuals, quality_bins


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("fits", type=Path)
    parser.add_argument("--gaia-cache", type=Path, required=True)
    parser.add_argument("--residual-cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=25)
    parser.add_argument("--bin-hours", type=float, default=3.0)
    parser.add_argument("--velocity-step", type=float, default=0.04)
    parser.add_argument("--vx-min", type=float, default=-6.0)
    parser.add_argument("--vx-max", type=float, default=-0.8)
    parser.add_argument("--vy-min", type=float, default=-3.2)
    parser.add_argument("--vy-max", type=float, default=3.2)
    parser.add_argument("--min-speed", type=float, default=1.0)
    parser.add_argument("--max-speed", type=float, default=6.0)
    parser.add_argument("--parallactic-cone-deg", type=float, default=30.0)
    parser.add_argument("--margin", type=int, default=8)
    parser.add_argument("--seed", type=int, default=40)
    args = parser.parse_args()

    source, wcs, meta, residuals, coefficients = load_residuals(
        args.fits, args.gaia_cache, args.residual_cache, bin_hours=args.bin_hours
    )
    use_bins, rejection_meta = quality_bins(residuals, coefficients)
    tm = source.time[use_bins]
    data, weights, _ = blind_search.prepare_search_frames(residuals[use_bins], tm)
    reference_epoch = float(np.median(source.time))
    tau = tm - reference_epoch
    slope_offset = blind_search.quadratic_slope_offset(tau, weights)
    geometry = blind_search.parallax_geometry(wcs, reference_epoch, data.shape[1:])
    scale = blind_search.pixel_scale_deg(wcs, data.shape[1:])
    vxs_all, vys_all = blind_search.velocity_grid(
        args.vx_min, args.vx_max, args.velocity_step,
        args.vy_min, args.vy_max, args.velocity_step,
    )
    domain_all = blind_search.cone_domain(
        vxs_all, vys_all, geometry["parallax_direction_px_day"],
        min_speed=args.min_speed, max_speed=args.max_speed,
        max_angle_deg=args.parallactic_cone_deg,
    )
    indices = np.flatnonzero(domain_all)
    vxs = np.ascontiguousarray(vxs_all[indices])
    vys = np.ascontiguousarray(vys_all[indices])
    distances = np.array([
        blind_search.circular_distance_from_speed(speed, scale)
        for speed in np.hypot(vxs, vys)
    ])
    axs, ays = blind_search.curved_coefficients(geometry, distances)
    domain = np.ones(len(vxs), dtype=bool)

    rng = np.random.default_rng(args.seed)
    trials = []
    started_all = time.time()
    for trial in range(args.trials):
        scrambled_tau = np.ascontiguousarray(tau[rng.permutation(len(tau))])
        out = blind_search.scan_curved_velocities(
            data, weights, scrambled_tau, vxs, vys, axs, ays, args.margin
        )
        summary = blind_search.summarize_scan(out, vxs, vys, domain, axs=axs, ays=ays)
        for row in summary["clustered_candidates"]:
            row["mean_vx"], row["mean_vy"] = blind_search.mean_motion_velocity(row, slope_offset)
        trials.append(summary["clustered_candidates"])
        print(f"curve control trial {trial + 1}/{args.trials}", flush=True)

    result = {
        "mode": "curve-aware scrambled-time control candidates",
        "trial_count": len(trials),
        "seed": int(args.seed),
        "control_candidates": trials,
        "search_domain": {
            "speed_range_px_day": [args.min_speed, args.max_speed],
            "parallactic_cone_deg": args.parallactic_cone_deg,
            "velocity_step_px_day": args.velocity_step,
            "domain_trial_count": int(len(vxs)),
        },
        "curvature_model": geometry,
        "reference_epoch_btjd": reference_epoch,
        "quadratic_velocity_slope_offset_days": slope_offset,
        "elapsed_seconds": float(time.time() - started_all),
        **rejection_meta,
        **meta,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "blind-curve-control-metrics.json").write_text(
        json.dumps(blind_search.json_ready(result), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"trial_count": len(trials), "elapsed_seconds": result["elapsed_seconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
