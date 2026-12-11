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
from tess_ephemeris import TessEphemeris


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



def exact_random_path_calibration(candidate, data, weights, tau, vxs, vys, dx_offsets, dy_offsets):
    """Empirical path-noise calibration for an already measured scan candidate.

    The random-path score compares the candidate with the distribution of all
    exact curved trial paths through the same pixel.  The local score compares
    the same path's center with nearby positions in its stacked image.  This is
    the benchmark analogue of the paper's random-path/local normalization, but
    it is not yet the full Gaussian matched-filter image likelihood.
    """
    velocity_distance = (vxs - float(candidate["vx"]))**2 + (vys - float(candidate["vy"]))**2
    index = int(np.argmin(velocity_distance))
    values = blind_search.fixed_position_exact_path_values(
        data, weights, tau,
        float(candidate["x"]), float(candidate["y"]),
        vxs, vys, dx_offsets, dy_offsets,
    )[:, 0]
    finite = values[np.isfinite(values)]
    if len(finite) < 10:
        return {"random_path_score": None, "same_path_local_score": None}
    random_median = float(np.median(finite))
    random_scatter = float(pilot.mad(finite))
    target_value = float(values[index])
    random_score = (target_value - random_median) / random_scatter if random_scatter > 0 else np.nan
    dx = float(candidate["vx"]) * tau + dx_offsets[:, index]
    dy = float(candidate["vy"]) * tau + dy_offsets[:, index]
    stacked = pilot.stack(data, weights, np.vstack([dx, dy]))
    x = int(round(candidate["x"]))
    y = int(round(candidate["y"]))
    yy, xx = np.indices(stacked.shape)
    radius2 = (xx - x)**2 + (yy - y)**2
    local_mask = (radius2 <= 50.0**2) & (radius2 > 6.0**2) & np.isfinite(stacked)
    local_values = stacked[local_mask]
    if len(local_values) < 100 or not np.isfinite(stacked[y, x]):
        return {
            "random_path_score": float(random_score) if np.isfinite(random_score) else None,
            "same_path_local_score": None,
        }
    local_median = float(np.median(local_values))
    local_scatter = float(pilot.mad(local_values))
    local_score = (float(stacked[y, x]) - local_median) / local_scatter if local_scatter > 0 else np.nan
    approximate_local_random = (target_value - random_median) / local_scatter if local_scatter > 0 else np.nan
    return {
        "random_path_score": float(random_score) if np.isfinite(random_score) else None,
        "same_path_local_score": float(local_score) if np.isfinite(local_score) else None,
        "approximate_local_random_score": float(approximate_local_random) if np.isfinite(approximate_local_random) else None,
        "target_path_mean": target_value,
        "random_path_median": random_median,
        "random_path_scatter": random_scatter,
        "same_path_local_median": local_median,
        "same_path_local_scatter": local_scatter,
        "velocity_grid_index": index,
        "model": "exact curved paths; same-pixel random-velocity scatter plus same-path local spatial scatter; no Gaussian matched-filter correction yet",
    }


def fitted_truth_quadratic_track(tm, wcs, reference_epoch, observer_positions=None):
    """Benchmark-only quadratic truth coefficients, evaluated after selection."""
    track = pilot.model(
        Time(tm + 2457000, format="jd", scale="tdb"), wcs,
        observer_positions=observer_positions,
    )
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
    reference_jd = reference_epoch + 2457000.0
    ephemeris_half_span = float(np.max(np.abs(tau)) + 1.0)
    tess_ephemeris = TessEphemeris.load(
        reference_jd - ephemeris_half_span,
        reference_jd + ephemeris_half_span,
        cache_dir=args.ephemeris_cache,
        step_hours=args.ephemeris_step_hours,
        cache_only=args.ephemeris_cache_only,
    )
    geometry = blind_search.parallax_geometry(
        wcs, reference_epoch, data.shape[1:],
        observer_position_at=tess_ephemeris.position_equatorial,
        fit_offsets=tau,
        fit_weights=weights,
    )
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
    observer_path = blind_search.SectorObserverPath(
        wcs, reference_epoch, data.shape[1:], tau, weights,
        observer_position_at=tess_ephemeris.position_equatorial,
    )
    dx_offsets, dy_offsets = observer_path.trial_offsets(tau, distances)
    domain = np.ones(len(vxs), dtype=bool)

    started = time.time()
    forward = blind_search.scan_exact_velocities(
        data, weights, tau, vxs, vys, dx_offsets, dy_offsets, args.margin
    )
    scan_seconds = time.time() - started
    print(f"forward curved-time: scanned {len(vxs)} velocities in {scan_seconds:.1f}s", flush=True)

    result = {
        "mode": "blind curve-aware quadratic-motion scan; benchmark truth compared only after selection",
        "path_model": "exact tabulated TESS-spacecraft parallax path residuals scaled in inverse distance, plus trial-linear motion; quadratic coefficients retained only as sector approximations",
        "exact_observer_path": observer_path.summary,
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
        "time_offset_range_days": [float(np.min(tau)), float(np.max(tau))],
        "rate_half_step_day": float((np.max(tau) - np.min(tau)) / 2.0),
        "quadratic_velocity_slope_offset_days": slope_offset,
        "observer_ephemeris": "JPL Horizons TESS/-95 heliocentric ecliptic vectors; TDB; local cubic interpolation; sector-baseline quadratic scan coefficients",
        "observer_ephemeris_step_hours": float(args.ephemeris_step_hours),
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
        reversed_dx_offsets = np.ascontiguousarray(-dx_offsets[::-1, :])
        reversed_dy_offsets = np.ascontiguousarray(-dy_offsets[::-1, :])
        started = time.time()
        reversed_out = blind_search.scan_exact_velocities(
            reversed_data, reversed_weights, reversed_tau,
            vxs, vys, reversed_dx_offsets, reversed_dy_offsets, args.margin
        )
        print(f"reversed curved-time control: scanned {len(vxs)} velocities in {time.time() - started:.1f}s", flush=True)
        rng = np.random.default_rng(args.seed)
        permutation = rng.permutation(len(tau))
        scrambled_tau = np.ascontiguousarray(tau[permutation])
        scrambled_dx_offsets = np.ascontiguousarray(dx_offsets[permutation, :])
        scrambled_dy_offsets = np.ascontiguousarray(dy_offsets[permutation, :])
        started = time.time()
        permuted_out = blind_search.scan_exact_velocities(
            data, weights, scrambled_tau, vxs, vys,
            scrambled_dx_offsets, scrambled_dy_offsets, args.margin
        )
        print(f"scrambled curved-time control: scanned {len(vxs)} velocities in {time.time() - started:.1f}s", flush=True)
        result["time_controls"] = {
            "reversed_time": blind_search.summarize_scan(reversed_out, vxs, vys, domain, axs=reversed_axs, ays=reversed_ays),
            "permuted_time": blind_search.summarize_scan(permuted_out, vxs, vys, domain, axs=axs, ays=ays),
            "note": "Time controls are diagnostics, not a calibrated false-alarm probability; reversed curvature signs preserve the time-reversed trial paths.",
        }

    observer_positions = np.array([
        tess_ephemeris.position_equatorial(float(epoch) + 2457000.0)
        for epoch in tm
    ])
    truth = blind_search.fitted_truth_track(
        tm, wcs, reference_epoch, observer_positions=observer_positions
    )
    result["post_selection_benchmark_truth"] = truth
    quadratic_truth = fitted_truth_quadratic_track(
        tm, wcs, reference_epoch, observer_positions=observer_positions
    )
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
    for row in candidate_scores[:args.calibrate_candidates]:
        row["random_path_calibration"] = exact_random_path_calibration(
            row, data, weights, tau, vxs, vys, dx_offsets, dy_offsets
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
    parser.add_argument("--calibrate-candidates", type=int, default=20)
    parser.add_argument("--no-time-controls", action="store_true")
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--ephemeris-cache", type=Path, default=Path("tess-ephemeris-cache"))
    parser.add_argument("--ephemeris-step-hours", type=float, default=3.0)
    parser.add_argument("--ephemeris-cache-only", action="store_true")
    args = parser.parse_args()

    args.out.mkdir(exist_ok=True, parents=True)
    result, forward, vxs, vys, axs, ays, distances = scan_curve_search(args)
    (args.out / "blind-curve-metrics.json").write_text(
        json.dumps(blind_search.json_ready(result), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8"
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
    }), separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
