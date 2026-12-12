"""GPU circular-shift false-alarm ensemble for the matched-filter TESS scan.

Each control keeps the residual cube almost contiguous in time but circularly
shifts it relative to the trial path grid. This preserves most instrumental
temporal covariance while destroying the real moving-source alignment. The
scan maximum is already the maximum over all positions and velocities in the
cutout, so the ensemble calibrates the per-cutout trials factor directly.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import gumbel_r

import blind_search
from tess_ephemeris import TessEphemeris
from matched_filter_scan import (
    estimate_random_path_noise_scale,
    matched_random_path_calibration,
    paper_consistency_verdict,
    load_residuals,
    prepare_matched_filter_frames,
    quality_bins,
    normalize_scan_cube_two_stage,
    scan_exact_matched_cube_gpu,
    scan_exact_matched_velocities,
    scan_exact_matched_velocities_gpu,
    summarize_matched_scan,
    summarize_normalized_cube,
)


def circular_shift_control(numerator, inverse_variance, weights, shift, flip_x=True):
    shifted_num = np.roll(numerator, int(shift), axis=0)
    shifted_ivar = np.roll(inverse_variance, int(shift), axis=0)
    if flip_x:
        # Mirror the control noise field so real westward-moving sources no
        # longer lie inside the parallactic velocity cone. The mirror keeps the
        # noise power, spatial scale, and static-artifact population unchanged.
        shifted_num = shifted_num[:, :, ::-1]
        shifted_ivar = shifted_ivar[:, :, ::-1]
    return (
        np.ascontiguousarray(shifted_num),
        np.ascontiguousarray(shifted_ivar),
        np.ascontiguousarray(np.roll(weights, int(shift), axis=0)),
    )


def gumbel_tail_summary(maxima, threshold):
    values = np.asarray(maxima, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 8:
        return None
    loc, scale = gumbel_r.fit(values)
    if scale <= 0 or not np.isfinite(scale):
        return None
    tail = float(gumbel_r.sf(float(threshold), loc=loc, scale=scale))
    return {
        "loc": float(loc),
        "scale": float(scale),
        "tail_probability_at_threshold": tail,
        "method": "maximum-likelihood Gumbel fit to circular-shift scan maxima; extrapolation diagnostic",
    }


def block_permutation_order(length, block_bins, rng):
    """Return a reproducible permutation of contiguous time-bin blocks."""
    block_bins = max(1, int(block_bins))
    blocks = [np.arange(start, min(start + block_bins, int(length)), dtype=int) for start in range(0, int(length), block_bins)]
    order = np.concatenate([blocks[index] for index in rng.permutation(len(blocks))])
    return order


def permutation_control(numerator, inverse_variance, weights, order, flip_x=True):
    """Randomly permute time bins as a complementary fresh-noise-control diagnostic."""
    permuted_num = numerator[np.asarray(order, dtype=int)]
    permuted_ivar = inverse_variance[np.asarray(order, dtype=int)]
    permuted_weights = weights[np.asarray(order, dtype=int)]
    if flip_x:
        permuted_num = permuted_num[:, :, ::-1]
        permuted_ivar = permuted_ivar[:, :, ::-1]
    return (
        np.ascontiguousarray(permuted_num),
        np.ascontiguousarray(permuted_ivar),
        np.ascontiguousarray(permuted_weights),
    )


def finite_scan_top(summary):
    return next(
        (row for row in summary.get("top", []) if row.get("z") is not None and np.isfinite(row.get("z"))),
        None,
    )


def production_scan_control(numerator, inverse_variance, weights, tau, vxs, vys, dx_offsets, dy_offsets, noise_scale_factor, use_gpu=True):
    """Raw-scan control matching the production consistency-filtered candidate selection."""
    if use_gpu:
        scan = scan_exact_matched_velocities_gpu(
            numerator, inverse_variance, weights, tau, vxs, vys, dx_offsets, dy_offsets, 8
        )
    else:
        scan = scan_exact_matched_velocities(
            numerator, inverse_variance, weights, tau, vxs, vys, dx_offsets, dy_offsets, 8
        )
    return summarize_matched_scan(
        scan, vxs, vys, np.ones(len(vxs), dtype=bool), noise_scale_factor=noise_scale_factor
    )


def consistency_filtered_candidates(summary, numerator, inverse_variance, weights, tau, vxs, vys, dx_offsets, dy_offsets, noise_scale_factor, use_gpu=True, candidate_count=10):
    """Return clustered control candidates passing the production Han-style consistency cuts."""
    passing = []
    for candidate in summary.get("clustered_candidates", [])[:int(candidate_count)]:
        if float(candidate.get("z", 0.0)) + 1e-6 < 7.0:
            continue
        calibration = matched_random_path_calibration(
            candidate, numerator, inverse_variance, weights, tau, vxs, vys,
            dx_offsets, dy_offsets, noise_scale_factor=noise_scale_factor, use_gpu=use_gpu,
        )
        verdict = paper_consistency_verdict(calibration)
        if not verdict["passed"]:
            continue
        fixed = calibration.get("fixed_trial") or {}
        segments = fixed.get("segments") or {}
        passing.append({
            "rank": int(candidate["rank"]),
            "x": int(candidate["x"]),
            "y": int(candidate["y"]),
            "vx": float(candidate["vx"]),
            "vy": float(candidate["vy"]),
            "z": float(fixed.get("calibrated_matched_filter_snr")),
            "coverage_fraction": fixed.get("coverage_fraction"),
            "flux_chi2_per_dof": segments.get("flux_chi2_per_dof"),
            "without_strongest_fraction_of_full": segments.get("without_strongest_fraction_of_full"),
        })
    return passing


def production_consistency_control_summary(control_candidates, threshold_z):
    """Count control realizations/candidates passing production consistency selection."""
    passing_controls = 0
    exceeding_controls = 0
    passing_candidates = 0
    exceeding_candidates = 0
    for candidates in control_candidates:
        passing = list(candidates)
        exceeding = [
            candidate for candidate in passing
            if float(candidate.get("z", 0.0)) >= float(threshold_z)
        ]
        passing_controls += bool(passing)
        exceeding_controls += bool(exceeding)
        passing_candidates += len(passing)
        exceeding_candidates += len(exceeding)
    return {
        "consistency_pass_count": int(passing_controls),
        "consistency_exceedances_ge_threshold": int(exceeding_controls),
        "consistency_passing_candidate_count": int(passing_candidates),
        "consistency_exceeding_candidate_count": int(exceeding_candidates),
    }


def consistency_control_summary(rows, control_candidates, threshold_z, production_candidates_only):
    """Summarize consistency exceedances on the same statistic scale as the scan."""
    if production_candidates_only:
        return production_consistency_control_summary(control_candidates, threshold_z)
    return {
        "consistency_pass_count": int(sum(row["passes_consistency"] for row in rows)),
        "consistency_exceedances_ge_threshold": int(sum(
            row["passes_consistency"] and row["max_z"] >= threshold_z for row in rows
        )),
        "consistency_passing_candidate_count": None,
        "consistency_exceeding_candidate_count": None,
    }


def scan_control(numerator, inverse_variance, weights, tau, vxs, vys, dx_offsets, dy_offsets, noise_scale_factor, use_gpu=True):
    if use_gpu:
        cube = scan_exact_matched_cube_gpu(
            numerator, inverse_variance, weights, tau, vxs, vys, dx_offsets, dy_offsets, 8
        )
        normalized, *_ = normalize_scan_cube_two_stage(cube)
        interior_shape = (numerator.shape[1] - 16, numerator.shape[2] - 16)
        return summarize_normalized_cube(normalized, interior_shape, vxs, vys, margin=8)
    scan = scan_exact_matched_velocities(
        numerator, inverse_variance, weights, tau, vxs, vys, dx_offsets, dy_offsets, 8
    )
    summary = summarize_matched_scan(scan, vxs, vys, np.ones(len(vxs), dtype=bool), noise_scale_factor=noise_scale_factor)
    return summary


def target_matches(scan_metrics, truth_score_metrics):
    if truth_score_metrics is not None:
        return (
            truth_score_metrics.get("candidate_matches", []),
            truth_score_metrics.get("two_stage_matches") or [],
        )
    if scan_metrics is not None:
        return (
            scan_metrics.get("post_selection_candidate_matches", []),
            scan_metrics.get("post_selection_two_stage_matches") or [],
        )
    return [], []


def evaluate_file(args):
    source, wcs, meta, residuals, coefficients = load_residuals(
        args.fits, args.gaia_cache, args.residual_cache, bin_hours=args.bin_hours
    )
    use_bins, rejection_meta = quality_bins(residuals, coefficients, background_sigma=args.background_outlier_sigma)
    tm = source.time[use_bins]
    numerator, inverse_variance, weights, noise_scale, filter_meta = prepare_matched_filter_frames(
        residuals[use_bins], tm, filter_sigma=args.filter_sigma
    )
    reference_epoch = float(np.median(source.time))
    tau = tm - reference_epoch
    reference_jd = reference_epoch + 2457000.0
    half_span = float(np.max(np.abs(tau)) + 1.0)
    ephemeris = TessEphemeris.load(
        reference_jd - half_span, reference_jd + half_span,
        cache_dir=args.ephemeris_cache, step_hours=args.ephemeris_step_hours,
        cache_only=args.ephemeris_cache_only,
    )
    geometry = blind_search.parallax_geometry(
        wcs, reference_epoch, numerator.shape[1:], observer_position_at=ephemeris.position_equatorial,
        fit_offsets=tau, fit_weights=weights,
    )
    scale = blind_search.pixel_scale_deg(wcs, numerator.shape[1:])
    vxs_all, vys_all = blind_search.velocity_grid(-6.0, 0.0, args.velocity_step, -3.2, 3.2, args.velocity_step)
    domain_all = blind_search.cone_domain(
        vxs_all, vys_all, geometry["parallax_direction_px_day"],
        min_speed=args.min_speed, max_speed=args.max_speed, max_angle_deg=args.parallactic_cone_deg,
    )
    indices = np.flatnonzero(domain_all)
    vxs = np.ascontiguousarray(vxs_all[indices])
    vys = np.ascontiguousarray(vys_all[indices])
    speeds = np.hypot(vxs, vys)
    distances = np.array([blind_search.circular_distance_from_speed(speed, scale) for speed in speeds])
    observer_path = blind_search.SectorObserverPath(
        wcs, reference_epoch, numerator.shape[1:], tau, weights,
        observer_position_at=ephemeris.position_equatorial,
    )
    dx_offsets, dy_offsets = observer_path.trial_offsets(tau, distances)
    noise_calibration = estimate_random_path_noise_scale(
        numerator, inverse_variance, weights, tau, vxs, vys, dx_offsets, dy_offsets,
        margin=8, grid_count=args.noise_grid_count, use_gpu=not args.cpu,
    )
    noise_scale_factor = float(noise_calibration["noise_scale_factor"])

    scan_metrics = None
    if args.scan_metrics is not None and args.scan_metrics.exists():
        scan_metrics = json.loads(args.scan_metrics.read_text(encoding="utf-8"))
    truth_score_metrics = None
    if getattr(args, "truth_score", None) is not None and args.truth_score.exists():
        truth_score_metrics = json.loads(args.truth_score.read_text(encoding="utf-8"))
    target_z = None
    if scan_metrics is not None or truth_score_metrics is not None:
        target_rows, normalized_rows = target_matches(scan_metrics, truth_score_metrics)
        if args.production_candidates_only and target_rows:
            best = min(target_rows, key=lambda row: row["position_error_px"])
            target_z = float(best["z"])
        elif not args.cpu and normalized_rows:
            best = min(normalized_rows, key=lambda row: row["position_error_px"])
            target_z = float(best["z"])
        elif args.cpu and target_rows:
            best = min(target_rows, key=lambda row: row["position_error_px"])
            target_z = float(best["z"])
        elif scan_metrics is not None and scan_metrics.get("scan_backend"):
            raise ValueError(
                "scan/truth-score metrics do not contain the target statistic matching this control backend; "
                "GPU ensembles require two-stage normalized matches and CPU ensembles require forward-scan matches"
            )
    if target_z is None:
        target_z = float(args.threshold_z)

    max_shift_count = max(1, len(tau) - 1)
    permutation_mode = int(args.permutation_count) > 0
    if permutation_mode:
        shifts = np.arange(int(args.permutation_count), dtype=int)
        permutation_rng = np.random.default_rng(int(args.random_seed))
    elif args.all_shifts:
        shifts = np.arange(1, len(tau), dtype=int)
    else:
        shift_count = min(int(args.shift_count), max_shift_count)
        shifts = np.unique(np.linspace(1, len(tau) - 1, shift_count, dtype=int))
    rows = []
    skipped_controls = 0
    control_candidates = []
    production_maxima = []
    started = time.time()
    for index, shift in enumerate(shifts):
        if permutation_mode:
            shifted_num, shifted_ivar, shifted_weights = permutation_control(
                numerator, inverse_variance, weights,
                block_permutation_order(len(tau), args.permutation_block_bins, permutation_rng),
            )
        else:
            shifted_num, shifted_ivar, shifted_weights = circular_shift_control(
                numerator, inverse_variance, weights, shift
            )
        scan_function = production_scan_control if args.production_candidates_only else scan_control
        summary = scan_function(
            shifted_num, shifted_ivar, shifted_weights, tau, vxs, vys, dx_offsets, dy_offsets,
            noise_scale_factor, use_gpu=not args.cpu,
        )
        top = finite_scan_top(summary)
        if top is None:
            skipped_controls += 1
            if args.export_control_candidates or args.production_candidates_only:
                control_candidates.append([])
            print(f"control {index + 1}/{len(shifts)} skipped: no finite scan maximum", flush=True)
            continue
        calibration_noise_scale = noise_scale_factor if args.production_candidates_only else 1.0
        calibration = matched_random_path_calibration(
            top, shifted_num, shifted_ivar, shifted_weights, tau, vxs, vys,
            dx_offsets, dy_offsets, noise_scale_factor=calibration_noise_scale, use_gpu=not args.cpu,
        )
        if calibration.get("fixed_trial") is not None:
            calibration["fixed_trial"]["calibrated_matched_filter_snr"] = float(top["z"])
            consistency_threshold = 7.0 if args.production_candidates_only else float(target_z or 7.0)
            consistency = paper_consistency_verdict(calibration, min_calibrated_snr=consistency_threshold)
        else:
            consistency = {"passed": False, "checks": {"fixed_trial_coverage": False}}
        row = {
            "control_index": int(index),
            "shift": None if permutation_mode else int(shift),
            "max_z": float(top["z"]),
            "max_raw_snr": float(top.get("raw_matched_filter_snr", top["z"])),
            "x": int(top["x"]),
            "y": int(top["y"]),
            "vx": float(top["vx"]),
            "vy": float(top["vy"]),
            "flux_chi2_per_dof": (calibration.get("fixed_trial") or {}).get("segments", {}).get("flux_chi2_per_dof"),
            "without_strongest_fraction": (calibration.get("fixed_trial") or {}).get("segments", {}).get("without_strongest_fraction_of_full"),
            "passes_consistency": bool(consistency["passed"]),
            "consistency_checks": consistency["checks"],
        }
        if args.export_control_candidates or args.production_candidates_only:
            production_summary = summary if args.production_candidates_only else production_scan_control(
                shifted_num, shifted_ivar, shifted_weights, tau, vxs, vys,
                dx_offsets, dy_offsets, noise_scale_factor, use_gpu=not args.cpu,
            )
            passing = consistency_filtered_candidates(
                production_summary, shifted_num, shifted_ivar, shifted_weights, tau,
                vxs, vys, dx_offsets, dy_offsets, noise_scale_factor,
                use_gpu=not args.cpu, candidate_count=args.candidate_consistency_count,
            )
            production_top = finite_scan_top(production_summary)
            control_candidates.append(passing)
            if production_top is None:
                row["production_max_z"] = None
            else:
                production_maxima.append(float(production_top["z"]))
                row["production_max_z"] = float(production_top["z"])
            row["production_consistency_candidate_count"] = int(len(passing))
        rows.append(row)
        control_label = "permutation" if permutation_mode else "shift"
        print(f"control {index + 1}/{len(shifts)} {control_label}={shift} max_z={top['z']:.3f}", flush=True)
    elapsed = time.time() - started
    if not rows:
        raise ValueError("no control scan produced a finite maximum at the required coverage")
    maxima = np.array([row["max_z"] for row in rows], dtype=float)
    exceed = int(np.count_nonzero(maxima >= target_z))
    empirical = (exceed + 1.0) / (len(maxima) + 1.0)
    fit = gumbel_tail_summary(maxima, target_z)

    height, width = numerator.shape[1:]
    interior_positions = (height - 16) * (width - 16)
    trials_per_cutout = int(interior_positions * len(vxs))
    cutout_width_deg = width * float(scale)**0.5 if scale < 1 else 0.496
    # TESS has four 24 x 24 degree cameras in a 24 x 96 degree strip.
    tess_strip_area_deg2 = 24.0 * 96.0
    cutout_area_deg2 = float((width * 21.0 / 3600.0) * (height * 21.0 / 3600.0))
    cutouts_per_sector = tess_strip_area_deg2 / cutout_area_deg2
    extrapolated_cutouts = cutouts_per_sector * float(args.sectors)
    gumbel_all_sky = None
    if fit is not None:
        gumbel_all_sky = float(1.0 - (1.0 - min(fit["tail_probability_at_threshold"], 1.0))**extrapolated_cutouts)
    control_family_label = "random-block-permutation" if permutation_mode else "circular-shift"
    output = blind_search.json_ready({
        "mode": f"GPU {control_family_label} " + ("production-candidate" if args.production_candidates_only else "matched-filter") + " false-alarm ensemble",
        "production_candidates_only": bool(args.production_candidates_only),
        "control_model": ("x-mirrored random time permutations destroy true moving-source alignment; contiguous blocks preserve short-range temporal noise covariance" if permutation_mode else "x-mirrored circular time shifts preserve most temporal/spatial noise covariance but move real westward sources outside the search cone"),
        "control_generation": (("random_time_permutation" if int(args.permutation_block_bins) == 1 else "random_block_time_permutation") if permutation_mode else "circular_time_shift"),
        "permutation_block_bins": int(args.permutation_block_bins) if permutation_mode else None,
        "random_seed": int(args.random_seed) if permutation_mode else None,
        "control_count": int(len(rows)),
        "requested_control_count": int(len(shifts)),
        "skipped_no_finite_scan_maximum_count": int(skipped_controls),
        "elapsed_seconds": float(elapsed),
        "scan_backend": "cpu-numba" if args.cpu else "gpu-cupy-float32",
        "threshold_z": float(target_z),
        "threshold_source": (
            "post-selection benchmark truth-score production raw-scan z when available"
            if truth_score_metrics is not None and args.production_candidates_only
            else "post-selection benchmark truth-score two-stage normalized scan z when available"
            if truth_score_metrics is not None
            else "post-selection benchmark target production raw-scan z when available"
            if scan_metrics is not None and args.production_candidates_only
            else "post-selection benchmark target two-stage normalized scan z when available"
            if scan_metrics is not None
            else "manual threshold"
        ),
        "truth_score": str(args.truth_score) if getattr(args, "truth_score", None) is not None else None,
        "empirical_exceedances": int(exceed),
        "empirical_one_sided_rate_plus_one": float(empirical),
        **consistency_control_summary(rows, control_candidates, target_z, args.production_candidates_only),
        "max_control_z": float(np.max(maxima)),
        "median_control_z": float(np.median(maxima)),
        "min_control_z": float(np.min(maxima)),
        "gumbel_fit": fit,
        "controls": rows,
        "trials": {
            "interior_positions_per_cutout": int(interior_positions),
            "velocities_per_position": int(len(vxs)),
            "position_velocity_trials_per_cutout": int(trials_per_cutout),
            "cutout_area_deg2": float(cutout_area_deg2),
            "tess_strip_area_deg2": float(tess_strip_area_deg2),
            "cutout_equivalents_per_sector": float(cutouts_per_sector),
            "sectors_assumed": int(args.sectors),
            "cutout_equivalents_total": float(extrapolated_cutouts),
            "position_velocity_trials_total": float(trials_per_cutout * extrapolated_cutouts),
            "gumbel_extrapolated_all_sky_probability": gumbel_all_sky,
            "note": "The scan maximum already marginalizes over position-velocity trials within a cutout; extrapolation across independent cutouts is approximate and does not include cross-epoch linking trials.",
        },
        "production_candidate_export": {
            "enabled": bool(args.export_control_candidates or args.production_candidates_only),
            "candidate_consistency_count": int(args.candidate_consistency_count),
            "passing_candidate_counts": [len(candidates) for candidates in control_candidates],
            "control_index_aligned": True,
            "max_raw_scan_z": None if not production_maxima else float(np.max(production_maxima)),
            "median_raw_scan_z": None if not production_maxima else float(np.median(production_maxima)),
            "selection_model": "production raw-scan clustered candidates passing Han-style calibrated-S/N and segment-consistency cuts",
        },
        "control_candidates": control_candidates if (args.export_control_candidates or args.production_candidates_only) else None,
        "time_offset_range_days": [float(np.min(tau)), float(np.max(tau))],
        "noise_scale_factor": noise_scale_factor,
        "input_bins": int(len(source.time)),
        "retained_bins": int(len(tm)),
        "reference_epoch_btjd": reference_epoch,
        **rejection_meta,
        **meta,
    })
    args.out.write_text(json.dumps(output, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(blind_search.json_ready({
        "controls": len(rows),
        "max_control_z": output["max_control_z"],
        "threshold_z": target_z,
        "empirical_rate_plus_one": empirical,
        "gumbel_tail": None if fit is None else fit["tail_probability_at_threshold"],
        "all_sky_gumbel_probability": gumbel_all_sky,
        "elapsed_seconds": elapsed,
    }), separators=(",", ":"), allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("fits", type=Path)
    parser.add_argument("--gaia-cache", type=Path, default=Path("gaia-dr3-cache.ecsv"))
    parser.add_argument("--residual-cache", type=Path, default=Path("gaia-residual-cache.npz"))
    parser.add_argument("--scan-metrics", type=Path, default=None)
    parser.add_argument("--truth-score", type=Path, default=None)
    parser.add_argument("--ephemeris-cache", type=Path, default=Path("tess-ephemeris-cache"))
    parser.add_argument("--ephemeris-cache-only", action="store_true")
    parser.add_argument("--ephemeris-step-hours", type=float, default=3.0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shift-count", type=int, default=48)
    parser.add_argument("--all-shifts", action="store_true", help="evaluate every nonzero circular time shift")
    parser.add_argument("--permutation-count", type=int, default=0, help="evaluate this many reproducible random time permutations instead of circular shifts")
    parser.add_argument("--random-seed", type=int, default=20261211, help="random permutation seed")
    parser.add_argument("--permutation-block-bins", type=int, default=8, help="contiguous time-bin block size for permutation controls")
    parser.add_argument("--sectors", type=int, default=3)
    parser.add_argument("--threshold-z", type=float, default=7.0)
    parser.add_argument("--bin-hours", type=float, default=3.0)
    parser.add_argument("--background-outlier-sigma", type=float, default=3.0)
    parser.add_argument("--filter-sigma", type=float, default=0.8)
    parser.add_argument("--velocity-step", type=float, default=0.04)
    parser.add_argument("--min-speed", type=float, default=1.0)
    parser.add_argument("--max-speed", type=float, default=6.0)
    parser.add_argument("--parallactic-cone-deg", type=float, default=30.0)
    parser.add_argument("--noise-grid-count", type=int, default=5)
    parser.add_argument("--export-control-candidates", action="store_true", help="save production consistency-filtered clustered candidates for chain-level controls")
    parser.add_argument("--production-candidates-only", action="store_true", help="scan controls once in production raw-scan mode and export consistency-filtered candidates")
    parser.add_argument("--candidate-consistency-count", type=int, default=10)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    evaluate_file(args)


if __name__ == "__main__":
    main()
