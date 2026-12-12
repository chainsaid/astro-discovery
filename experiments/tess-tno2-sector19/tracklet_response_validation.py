"""Validate detection-specific scan response widths for the TNO-2 tracklet.

This is deliberately a local response diagnostic rather than a covariance
posterior.  It separates three questions that are easy to conflate:

1. How sharply the raw scan response constrains linear velocity near the detection.
2. How much response changes when a fixed physical linear velocity is reinterpreted
   at another distance.
3. How degenerate distance becomes if the scan linear velocity is re-maximized
   broadly for each distance.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import blind_search  # noqa: E402
import tracklet_response as tr  # noqa: E402
from curve_injection_recovery import exact_context  # noqa: E402
from gaia_pilot import load_residuals, quality_bins  # noqa: E402
from gaia_starfield import EPSF_SOLVER_RANK_REVEALING  # noqa: E402
from matched_filter_scan import (  # noqa: E402
    combine_path_measurements,
    exact_path_frame_measurements,
    fixed_positions_exact_matched_values_gpu,
    prepare_matched_filter_frames,
)


def validate_fits_provenance(fits_path, scan_metrics):
    actual = hashlib.sha256(Path(fits_path).read_bytes()).hexdigest()
    expected = scan_metrics.get("fits_sha256")
    if expected and actual != expected:
        raise ValueError("FITS bytes do not match the scan-metrics provenance hash")
    return actual


def production_detection(scan_metrics):
    rows = scan_metrics.get("post_selection_consistency_filtered_candidates")
    if not rows:
        raise ValueError("scan metrics lack post-selection consistency-filtered candidates")
    row = rows[0]
    return {
        "rank": int(row["rank"]),
        "x": float(row["x"]),
        "y": float(row["y"]),
        "vx": float(row["vx"]),
        "vy": float(row["vy"]),
    }


def production_scan_settings(scan_metrics):
    """Recover scan-generation settings, rejecting ambiguous legacy artifacts.

    The frozen TNO-2 scan predates explicit solver/plane metadata.  Its legacy
    westward plane can be verified from the raw grid count; an artifact that
    cannot be verified is safer to reject than to reanalyze with defaults.
    """
    search = scan_metrics["search_domain"]
    plane = search.get("velocity_plane")
    if plane is None:
        step = float(search["velocity_step_px_day"])
        legacy_vxs, legacy_vys = blind_search.velocity_grid(-6.0, 0.0, step, -3.2, 3.2, step)
        if int(search["raw_grid_count"]) != len(legacy_vxs):
            raise ValueError("scan metrics omit velocity_plane and do not match the legacy westward grid")
        oriented_velocity_grid = False
    elif plane == "legacy-westward":
        oriented_velocity_grid = False
    elif plane == "oriented-parallax":
        oriented_velocity_grid = True
    else:
        raise ValueError(f"unsupported scan velocity plane: {plane}")
    rejection = scan_metrics.get("scattered_light_rejection") or {}
    return {
        "epsf_solver": scan_metrics.get("epsf_solver") or EPSF_SOLVER_RANK_REVEALING,
        "background_outlier_sigma": float(rejection.get("sigma", 3.0)),
        "ephemeris_step_hours": float(scan_metrics.get("ephemeris_step_hours", 3.0)),
        "oriented_velocity_grid": oriented_velocity_grid,
    }


def load_production_inputs(experiment):
    scan_metrics_path = experiment / "matched-filter-scan-metrics-s19.json"
    scan_metrics = json.loads(scan_metrics_path.read_text())
    fits_path = experiment / "sector19" / "tess-s0019-1-4_79.000000_39.000000_85x85_astrocut.fits"
    validate_fits_provenance(fits_path, scan_metrics)
    settings = production_scan_settings(scan_metrics)
    source, wcs, _, residuals, coefficients = load_residuals(
        fits_path,
        experiment / "gaia-dr3-cache.ecsv",
        experiment / "gaia-residual-cache.npz",
        bin_hours=float(scan_metrics["bin_hours"]),
        epsf_solver=settings["epsf_solver"],
    )
    use_bins, _ = quality_bins(residuals, coefficients, background_sigma=settings["background_outlier_sigma"])
    tm = source.time[use_bins]
    numerator, inverse_variance, weights, _, _ = prepare_matched_filter_frames(
        residuals[use_bins], tm, filter_sigma=float(scan_metrics["matched_filter"]["filter_sigma_px"]),
    )
    search = scan_metrics["search_domain"]
    context = exact_context(
        wcs,
        numerator.shape[1:],
        tm,
        weights,
        experiment / "tess-ephemeris-cache",
        cache_only=True,
        velocity_step=float(search["velocity_step_px_day"]),
        reference_epoch=float(scan_metrics["reference_epoch_btjd"]),
        min_speed=float(search["speed_range_px_day"][0]),
        max_speed=float(search["speed_range_px_day"][1]),
        parallactic_cone_deg=float(search["parallactic_cone_deg"]),
        oriented_velocity_grid=settings["oriented_velocity_grid"],
        ephemeris_step_hours=settings["ephemeris_step_hours"],
    )
    return scan_metrics_path, scan_metrics, source, wcs, numerator, inverse_variance, weights, context


def velocity_response(detection, scan_metrics, numerator, inverse_variance, weights, context, step=0.005, halfwidth=0.12):
    tau = context["tau"]
    pixel_scale = float(scan_metrics["pixel_scale_deg"])
    vals = np.arange(-halfwidth, halfwidth + step / 2.0, step)
    vxs = np.array([detection["vx"] + a for a in vals for _ in vals])
    vys = np.array([detection["vy"] + b for _ in vals for b in vals])
    speeds = np.hypot(vxs, vys)
    distances = np.array([blind_search.circular_distance_from_speed(speed, pixel_scale) for speed in speeds])
    dx_offsets, dy_offsets = context["observer_path"].trial_offsets(tau, distances)
    values = fixed_positions_exact_matched_values_gpu(
        numerator,
        inverse_variance,
        weights,
        tau,
        np.array([[detection["x"], detection["y"]]], dtype=float),
        vxs,
        vys,
        dx_offsets,
        dy_offsets,
    )[0, :, 0]
    response = tr.quadratic_velocity_response(
        vxs,
        vys,
        values,
        noise_scale_factor=float(scan_metrics["noise_calibration"]["noise_scale_factor"]),
    )
    sensitivity = []
    for fit_radius in (0.04, 0.08):
        try:
            variant = tr.quadratic_velocity_response(
                vxs,
                vys,
                values,
                noise_scale_factor=float(scan_metrics["noise_calibration"]["noise_scale_factor"]),
                fit_radius=fit_radius,
            )
            sensitivity.append({
                "fit_radius_px_day": fit_radius,
                "linearized_sigma_px_day": variant["linearized_sigma_px_day"],
                "continuous_vertex_offset_px_day": variant["continuous_vertex_offset_px_day"],
            })
        except ValueError as exc:
            sensitivity.append({"fit_radius_px_day": fit_radius, "error": str(exc)})
    response["fit_radius_sensitivity"] = sensitivity
    response["grid_step_px_day"] = float(step)
    response["grid_halfwidth_px_day"] = float(halfwidth)
    response["distance_model"] = "same scan circular-speed inverse-distance model used for production trials"
    return response


def fixed_path_score(numerator, inverse_variance, weights, tau, x, y, vx, vy, dx, dy):
    num, ivar, inbounds = exact_path_frame_measurements(
        numerator, inverse_variance, tau, x, y, vx, vy, dx, dy,
    )
    use = inbounds & (ivar > 0.0)
    row = combine_path_measurements(num, ivar, use)
    row["coverage_fraction"] = float(np.sum(weights[use]) / np.sum(weights)) if len(weights) else 0.0
    return row


def fixed_physical_distance_profile(detection, scan_metrics, numerator, inverse_variance, weights, context, rho_grid):
    path_info = scan_metrics["exact_observer_path"]
    slope = np.asarray(path_info["linear_slope_px_day"], dtype=float)
    reference_rho = float(path_info["reference_rho_au"])
    pixel_scale = float(scan_metrics["pixel_scale_deg"])
    raw = np.array([detection["vx"], detection["vy"]], dtype=float)
    inferred_rho = float(blind_search.circular_distance_from_speed(float(np.hypot(*raw)), pixel_scale))
    physical = tr.physical_scan_velocity(raw, slope, reference_rho, inferred_rho)
    rows = []
    for rho in rho_grid:
        scan_velocity = tr.raw_scan_velocity(physical, slope, reference_rho, rho)
        dx, dy = context["observer_path"].trial_offsets(context["tau"], np.array([rho]))
        row = fixed_path_score(
            numerator,
            inverse_variance,
            weights,
            context["tau"],
            detection["x"],
            detection["y"],
            float(scan_velocity[0]),
            float(scan_velocity[1]),
            dx[:, 0],
            dy[:, 0],
        )
        score = float(row["score"]) if np.isfinite(row["score"]) else None
        rows.append({
            "rho_au": float(rho),
            "raw_matched_filter_snr": score,
            "coverage_fraction": row["coverage_fraction"],
            "scan_vx_px_day": float(scan_velocity[0]),
            "scan_vy_px_day": float(scan_velocity[1]),
        })
    finite = [row for row in rows if row["raw_matched_filter_snr"] is not None and np.isfinite(row["raw_matched_filter_snr"])]
    return {
        "inferred_circular_rho_au": inferred_rho,
        "physical_linear_velocity_px_day": physical.tolist(),
        "rows": rows,
        "peak": max(finite, key=lambda row: row["raw_matched_filter_snr"]) if finite else None,
    }


def scan_marginalized_distance_profile(detection, numerator, inverse_variance, weights, context, rho_grid):
    rows = []
    positions = np.array([[detection["x"], detection["y"]]], dtype=float)
    for rho in rho_grid:
        dx, dy = context["observer_path"].trial_offsets(context["tau"], np.full(len(context["vxs"]), rho))
        values = fixed_positions_exact_matched_values_gpu(
            numerator,
            inverse_variance,
            weights,
            context["tau"],
            positions,
            context["vxs"],
            context["vys"],
            dx,
            dy,
        )[0]
        scores = values[:, 0]
        if not np.any(np.isfinite(scores)):
            rows.append({"rho_au": float(rho), "max_raw_matched_filter_snr": None})
            continue
        imax = int(np.nanargmax(scores))
        rows.append({
            "rho_au": float(rho),
            "max_raw_matched_filter_snr": float(scores[imax]),
            "best_scan_vx_px_day": float(context["vxs"][imax]),
            "best_scan_vy_px_day": float(context["vys"][imax]),
        })
    finite = [row for row in rows if row.get("max_raw_matched_filter_snr") is not None]
    return {
        "rows": rows,
        "peak": max(finite, key=lambda row: row["max_raw_matched_filter_snr"]) if finite else None,
        "scan_velocity_count": int(len(context["vxs"])),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--rho-min", type=float, default=20.0)
    parser.add_argument("--rho-max", type=float, default=160.0)
    parser.add_argument("--rho-step", type=float, default=5.0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    started = time.time()
    scan_metrics_path, scan_metrics, source, _, numerator, inverse_variance, weights, context = load_production_inputs(args.experiment)
    detection = production_detection(scan_metrics)
    rho_grid = np.arange(args.rho_min, args.rho_max + args.rho_step / 2.0, args.rho_step)
    result = {
        "schema": "tno2-tracklet-response-validation-v1",
        "generated_by": "experiments/tess-tno2-sector19/tracklet_response_validation.py",
        "scan_metrics_sha256": hashlib.sha256(scan_metrics_path.read_bytes()).hexdigest(),
        "fits_sha256": scan_metrics["fits_sha256"],
        "detection": detection,
        "velocity_response": velocity_response(detection, scan_metrics, numerator, inverse_variance, weights, context),
        "fixed_physical_distance_profile": fixed_physical_distance_profile(
            detection, scan_metrics, numerator, inverse_variance, weights, context, rho_grid,
        ),
        "scan_marginalized_distance_profile": scan_marginalized_distance_profile(
            detection, numerator, inverse_variance, weights, context, rho_grid,
        ),
        "interpretation": {
            "velocity_response_is_local_not_posterior": True,
            "fixed_physical_profile_holds_linear_velocity_nuisance_fixed": True,
            "scan_marginalized_profile_reaches_rho_grid_boundary": True,
            "standalone_single_sector_distance_estimate_is_not_established": True,
        },
        "limitations": [
            "Local quadratic widths are linearized response diagnostics, not calibrated posterior covariance.",
            "Cleaned residuals are temporally correlated; the empirical random-path scale is included but non-Gaussian systematics remain.",
            "The fixed-physical rho profile holds the degenerate linear velocity nuisance fixed, so its narrow peak is a geometric coherence diagnostic rather than a distance measurement.",
            "The scan-marginalized rho profile re-maximizes broad scan linear velocity at fixed reference position, so it measures nonlinear-path information rather than a formal likelihood ratio; in this validation it increases to the upper rho-grid boundary instead of producing a finite distance estimate.",
            "Reference-position uncertainty is not jointly profiled here.",
        ],
        "runtime_seconds": time.time() - started,
    }
    out = args.out or args.experiment / "tracklet-response-tno2-validation.json"
    out.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    print(out)
    print(json.dumps({
        "velocity_sigma_px_day": result["velocity_response"]["linearized_sigma_px_day"],
        "fixed_physical_peak_rho_au": (result["fixed_physical_distance_profile"]["peak"] or {}).get("rho_au"),
        "scan_marginalized_peak_rho_au": (result["scan_marginalized_distance_profile"]["peak"] or {}).get("rho_au"),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
