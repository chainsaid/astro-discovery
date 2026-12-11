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
    target_z = None
    if scan_metrics is not None:
        target_matches = scan_metrics.get("post_selection_candidate_matches", [])
        normalized_matches = scan_metrics.get("post_selection_two_stage_matches") or []
        if not args.cpu and normalized_matches:
            best = min(normalized_matches, key=lambda row: row["position_error_px"])
            target_z = float(best["z"])
        elif args.cpu and target_matches:
            best = min(target_matches, key=lambda row: row["position_error_px"])
            target_z = float(best["z"])
        elif scan_metrics.get("scan_backend"):
            raise ValueError(
                "scan metrics do not contain the target statistic matching this control backend; "
                "GPU ensembles require post_selection_two_stage_matches and CPU ensembles require post_selection_candidate_matches"
            )
    if target_z is None:
        target_z = float(args.threshold_z)

    max_shift_count = max(1, len(tau) - 1)
    if args.all_shifts:
        shifts = np.arange(1, len(tau), dtype=int)
    else:
        shift_count = min(int(args.shift_count), max_shift_count)
        shifts = np.unique(np.linspace(1, len(tau) - 1, shift_count, dtype=int))
    rows = []
    started = time.time()
    for index, shift in enumerate(shifts):
        shifted_num, shifted_ivar, shifted_weights = circular_shift_control(numerator, inverse_variance, weights, shift)
        summary = scan_control(
            shifted_num, shifted_ivar, shifted_weights, tau, vxs, vys, dx_offsets, dy_offsets,
            noise_scale_factor, use_gpu=not args.cpu,
        )
        top = summary["top"][0]
        calibration = matched_random_path_calibration(
            top, shifted_num, shifted_ivar, shifted_weights, tau, vxs, vys,
            dx_offsets, dy_offsets, noise_scale_factor=1.0, use_gpu=not args.cpu,
        )
        if calibration.get("fixed_trial") is not None:
            calibration["fixed_trial"]["calibrated_matched_filter_snr"] = float(top["z"])
            consistency = paper_consistency_verdict(calibration, min_calibrated_snr=float(target_z or 7.0))
        else:
            consistency = {"passed": False, "checks": {"fixed_trial_coverage": False}}
        rows.append({
            "shift": int(shift),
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
        })
        print(f"control {index + 1}/{len(shifts)} shift={shift} max_z={top['z']:.3f}", flush=True)
    elapsed = time.time() - started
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
    output = blind_search.json_ready({
        "mode": "GPU circular-shift matched-filter false-alarm ensemble",
        "control_model": "x-mirrored circular time shifts preserve most temporal/spatial noise covariance but move real westward sources outside the search cone",
        "control_count": int(len(rows)),
        "elapsed_seconds": float(elapsed),
        "scan_backend": "cpu-numba" if args.cpu else "gpu-cupy-float32",
        "threshold_z": float(target_z),
        "threshold_source": "post-selection benchmark target two-stage normalized scan z when available" if scan_metrics is not None else "manual threshold",
        "empirical_exceedances": int(exceed),
        "empirical_one_sided_rate_plus_one": float(empirical),
        "consistency_pass_count": int(sum(row["passes_consistency"] for row in rows)),
        "consistency_exceedances_ge_threshold": int(sum(
            row["passes_consistency"] and row["max_z"] >= target_z for row in rows
        )),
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
    parser.add_argument("--ephemeris-cache", type=Path, default=Path("tess-ephemeris-cache"))
    parser.add_argument("--ephemeris-cache-only", action="store_true")
    parser.add_argument("--ephemeris-step-hours", type=float, default=3.0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shift-count", type=int, default=48)
    parser.add_argument("--all-shifts", action="store_true", help="evaluate every nonzero circular time shift")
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
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    evaluate_file(args)


if __name__ == "__main__":
    main()
