"""Curve-aware blind shift-and-stack scan of Gaia-subtracted TESS cutouts.

This is the benchmark-scale analogue of the Han et al. curved-path search:
 velocities span 1--6 px/day within a cone around the local parallactic direction,
 and each velocity receives the quadratic circular-orbit/parallax curvature implied
 by the opposition distance approximation.  It remains a small-cutout reproduction,
 not the all-sky GPU survey or a calibrated random-path noise model.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import blind_search
import pilot
from astropy.time import Time
from gaia_pilot import load_residuals, quality_bins


def consistency_summary(fixed_scores):
    segments = fixed_scores["forward_time"]["segments"]
    chi2 = segments["flux_chi2_per_dof"]
    fraction = segments["without_strongest_fraction_of_full"]
    return {
        "flux_chi2_per_dof": chi2,
        "without_strongest_fraction_of_full": fraction,
        "measured_segment_count": segments["measured_count"],
        "passes_paper_like_cuts": bool(
            chi2 is not None
            and chi2 < 2.5
            and fraction is not None
            and fraction > 0.6
            and segments["measured_count"] >= 4
        ),
    }



def fitted_truth_quadratic_track(tm, wcs, reference_epoch):
    """Benchmark-only quadratic truth coefficients, evaluated after selection."""
    track = pilot.model(Time(tm + 2457000, format="jd", scale="tdb"), wcs)
    design = np.vstack([np.ones_like(tm), tm - reference_epoch, 0.5 * (tm - reference_epoch)**2]).T
    cx = np.linalg.lstsq(design, track[0], rcond=None)[0]
    cy = np.linalg.lstsq(design, track[1], rcond=None)[0]
    return {
        "x": float(cx[0]), "vx": float(cx[1]), "ax": float(cx[2]),
        "y": float(cy[0]), "vy": float(cy[1]), "ay": float(cy[2]),
    }

def scan_curve_search(args):
    source, wcs, meta, residuals, coefficients = load_residuals(
        args.fits, args.gaia_cache, args.residual_cache, bin_hours=args.bin_hours
    )
    use_bins, rejection_meta = quality_bins(
        residuals, coefficients, background_sigma=args.background_outlier_sigma
    )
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
    speeds = np.hypot(vxs, vys)
    distances = np.array([
        blind_search.circular_distance_from_speed(speed, scale)
        for speed in speeds
    ])
    axs, ays = blind_search.curved_coefficients(geometry, distances)
    domain = np.ones(len(vxs), dtype=bool)

    started = time.time()
    forward = blind_search.scan_curved_velocities(
        data, weights, tau, vxs, vys, axs, ays, args.margin
    )
    scan_seconds = time.time() - started
    print(f"forward curved-time: scanned {len(vxs)} velocities in {scan_seconds:.1f}s", flush=True)

    result = {
        "mode": "blind curve-aware quadratic-motion scan; benchmark truth compared only after selection",
        "path_model": "parallax curvature interpolated in inverse circular-orbit distance inferred from opposition angular speed",
        "search_domain": {
            "speed_range_px_day": [args.min_speed, args.max_speed],
            "parallactic_cone_deg": args.parallactic_cone_deg,
            "velocity_step_px_day": args.velocity_step,
            "raw_grid_count": int(len(vxs_all)),
            "domain_trial_count": int(len(vxs)),
        },
        "curvature_model": geometry,
        "pixel_scale_deg": scale,
        "input_bins": int(len(source.time)),
        "retained_bins": int(len(tm)),
        "reference_epoch_btjd": reference_epoch,
        "quadratic_velocity_slope_offset_days": slope_offset,
        **rejection_meta,
        **meta,
    }
    result["forward_time"] = blind_search.summarize_scan(
        forward, vxs, vys, domain, axs=axs, ays=ays
    )
    for rows in (result["forward_time"]["top"], result["forward_time"]["clustered_candidates"]):
        for row in rows:
            row["mean_vx"], row["mean_vy"] = blind_search.mean_motion_velocity(row, slope_offset)
    result["forward_time"]["scan_seconds"] = float(scan_seconds)

    if not args.no_time_controls:
        reversed_data, reversed_weights, reversed_tau = blind_search.reversed_time_frames(data, weights, tau)
        reversed_axs = np.ascontiguousarray(-axs)
        reversed_ays = np.ascontiguousarray(-ays)
        started = time.time()
        reversed_out = blind_search.scan_curved_velocities(
            reversed_data, reversed_weights, reversed_tau,
            vxs, vys, reversed_axs, reversed_ays, args.margin
        )
        print(f"reversed curved-time control: scanned {len(vxs)} velocities in {time.time() - started:.1f}s", flush=True)
        rng = np.random.default_rng(args.seed)
        scrambled_tau = np.ascontiguousarray(tau[rng.permutation(len(tau))])
        started = time.time()
        permuted_out = blind_search.scan_curved_velocities(
            data, weights, scrambled_tau, vxs, vys, axs, ays, args.margin
        )
        print(f"scrambled curved-time control: scanned {len(vxs)} velocities in {time.time() - started:.1f}s", flush=True)
        result["time_controls"] = {
            "reversed_time": blind_search.summarize_scan(reversed_out, vxs, vys, domain, axs=reversed_axs, ays=reversed_ays),
            "permuted_time": blind_search.summarize_scan(permuted_out, vxs, vys, domain, axs=axs, ays=ays),
            "note": "Time controls are diagnostics, not a calibrated false-alarm probability; reversed curvature signs preserve the time-reversed trial paths.",
        }

    truth = blind_search.fitted_truth_track(tm, wcs, reference_epoch)
    result["post_selection_benchmark_truth"] = truth
    quadratic_truth = fitted_truth_quadratic_track(tm, wcs, reference_epoch)
    result["post_selection_benchmark_quadratic_truth"] = quadratic_truth
    result["post_selection_candidate_matches"] = blind_search.match_truth(
        result["forward_time"]["clustered_candidates"], truth
    )
    result["post_selection_nearest_truth_trial"] = blind_search.nearest_truth_trial(
        forward, vxs, vys, domain, truth, axs=axs, ays=ays, slope_offset=slope_offset, grid_truth=quadratic_truth
    )
    candidate_scores = blind_search.candidate_fixed_trial_scores(
        data, weights, tau, result["forward_time"]["clustered_candidates"], max_candidates=args.score_candidates
    )
    for row in candidate_scores:
        row["consistency"] = consistency_summary(row)
    consistent = [row for row in candidate_scores if row["consistency"]["passes_paper_like_cuts"]]
    for index, row in enumerate(consistent, start=1):
        row["consistency_rank"] = index
    result["post_selection_candidate_fixed_trial_scores"] = candidate_scores
    result["consistent_candidates"] = consistent
    result["consistent_candidate_matches"] = blind_search.match_truth(consistent, truth) if consistent else []
    nearest = result["post_selection_nearest_truth_trial"]
    stationary = dict(nearest, vx=0.0, vy=0.0, ax=0.0, ay=0.0)
    reversed_data, reversed_weights, reversed_tau = blind_search.reversed_time_frames(data, weights, tau)
    nearest_scores = {
        "forward_time": blind_search.fixed_trial_scores(data, weights, tau, nearest),
        "reversed_time": blind_search.fixed_trial_scores(reversed_data, reversed_weights, reversed_tau, blind_search.time_reversed_candidate(nearest)),
        "stationary_velocity": blind_search.fixed_trial_scores(data, weights, tau, stationary),
    }
    nearest_scores["consistency"] = consistency_summary(nearest_scores)
    result["post_selection_nearest_truth_fixed_trial_scores"] = nearest_scores
    return result, forward, vxs, vys, axs, ays, distances


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("fits", type=Path)
    parser.add_argument("--gaia-cache", type=Path, default=Path("gaia-dr3-cache.ecsv"))
    parser.add_argument("--residual-cache", type=Path, default=Path("gaia-residual-cache.npz"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bin-hours", type=float, default=3.0)
    parser.add_argument("--background-outlier-sigma", type=float, default=3.0)
    parser.add_argument("--velocity-step", type=float, default=0.04)
    parser.add_argument("--vx-min", type=float, default=-6.0)
    parser.add_argument("--vx-max", type=float, default=-0.8)
    parser.add_argument("--vy-min", type=float, default=-3.2)
    parser.add_argument("--vy-max", type=float, default=3.2)
    parser.add_argument("--min-speed", type=float, default=1.0)
    parser.add_argument("--max-speed", type=float, default=6.0)
    parser.add_argument("--parallactic-cone-deg", type=float, default=30.0)
    parser.add_argument("--margin", type=int, default=8)
    parser.add_argument("--score-candidates", type=int, default=100)
    parser.add_argument("--no-time-controls", action="store_true")
    parser.add_argument("--seed", type=int, default=4)
    args = parser.parse_args()

    args.out.mkdir(exist_ok=True, parents=True)
    result, forward, vxs, vys, axs, ays, distances = scan_curve_search(args)
    (args.out / "blind-curve-metrics.json").write_text(
        json.dumps(blind_search.json_ready(result), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    np.savez_compressed(
        args.out / "blind-curve-scan-rows.npz",
        forward=forward, vxs=vxs, vys=vys, axs=axs, ays=ays, distances=distances,
    )
    print(json.dumps(blind_search.json_ready({
        "top_domain_candidate": result["forward_time"]["top"][0],
        "benchmark_truth": result["post_selection_benchmark_truth"],
        "benchmark_quadratic_truth": result["post_selection_benchmark_quadratic_truth"],
        "top_match": result["post_selection_candidate_matches"][0],
        "nearest_truth_trial": result["post_selection_nearest_truth_trial"],
        "nearest_truth_consistency": result["post_selection_nearest_truth_fixed_trial_scores"]["consistency"],
        "consistent_candidate_count": len(result["consistent_candidates"]),
        "top_consistent_match": result["consistent_candidate_matches"][0] if result["consistent_candidate_matches"] else None,
    }), indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
