"""Truth-free tracklet-response emission for production moving-object scans."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import blind_search  # noqa: E402
from curve_injection_recovery import exact_context  # noqa: E402
from gaia_pilot import load_residuals, quality_bins  # noqa: E402
from gaia_starfield import sha256_file  # noqa: E402
from matched_filter_scan import prepare_matched_filter_frames  # noqa: E402
from tracklet_response_validation import (  # noqa: E402
    fixed_physical_distance_profile,
    production_scan_settings,
    scan_marginalized_distance_profile,
    validate_fits_provenance,
    velocity_response,
)


def scan_code_fingerprint(script_path):
    from astro_discovery.mining.planner import script_code_dependencies  # noqa: PLC0415

    script_path = Path(script_path).resolve()
    return [
        {"path": str(path.relative_to(script_path.parent)), "sha256": sha256_file(path)}
        for path in sorted(script_code_dependencies(script_path), key=str)
    ]


def compact_write(payload, path):
    Path(path).write_text(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")


def production_detection(scan_metrics, candidate_rank=1, candidate_population="consistency_filtered"):
    if candidate_population == "consistency_filtered":
        rows = scan_metrics.get("post_selection_consistency_filtered_candidates") or []
        missing_rows_error = "scan metrics lack post-selection consistency-filtered candidates"
        missing_rank_error = f"scan metrics lack consistency-filtered candidate rank {candidate_rank}"
    elif candidate_population == "scan_state":
        rows = scan_metrics.get("post_selection_candidate_matched_calibrations") or []
        missing_rows_error = "scan metrics lack post-selection scan-state candidates"
        missing_rank_error = f"scan metrics lack scan-state candidate rank {candidate_rank}"
    else:
        raise ValueError(f"unknown candidate population: {candidate_population}")
    if not rows:
        raise ValueError(missing_rows_error)
    for row in rows:
        if int(row.get("rank", -1)) == int(candidate_rank):
            return {key: row[key] for key in ("rank", "x", "y", "vx", "vy")}
    raise ValueError(missing_rank_error)


def validate_observer_path_lineage(scan_metrics, context):
    expected = scan_metrics.get("exact_observer_path")
    observer_path = context.get("observer_path")
    actual = observer_path.summary if observer_path is not None else None
    if not expected or actual is None:
        raise ValueError("scan metrics or reconstructed context lack exact observer-path lineage")
    if float(actual["reference_rho_au"]) != float(expected["reference_rho_au"]):
        raise ValueError("reconstructed observer-path reference distance does not match scan metrics")
    for key, atol in (
        ("linear_slope_px_day", 1e-12),
        ("nonlinear_residual_rms_px", 1e-12),
        ("nonlinear_residual_max_px", 1e-12),
    ):
        if not np.allclose(actual[key], expected[key], rtol=0.0, atol=atol):
            raise ValueError(f"reconstructed observer-path {key} does not match scan metrics")


def load_scan_inputs(scan_metrics_path, fits_path, gaia_cache_path, residual_cache_path, ephemeris_cache_dir):
    scan_metrics_path = Path(scan_metrics_path)
    fits_path = Path(fits_path)
    gaia_cache_path = Path(gaia_cache_path)
    residual_cache_path = Path(residual_cache_path)
    ephemeris_cache_dir = Path(ephemeris_cache_dir)
    scan_metrics = json.loads(scan_metrics_path.read_text())
    validate_fits_provenance(fits_path, scan_metrics)
    settings = production_scan_settings(scan_metrics)
    source, wcs, _, residuals, coefficients = load_residuals(
        fits_path,
        gaia_cache_path,
        residual_cache_path,
        bin_hours=float(scan_metrics["bin_hours"]),
        epsf_solver=settings["epsf_solver"],
    )
    expected_gaia_hash = scan_metrics.get("gaia_cache_sha256")
    if expected_gaia_hash and sha256_file(gaia_cache_path) != expected_gaia_hash:
        raise ValueError("loaded Gaia cache does not match the production scan metrics provenance")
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
        ephemeris_cache_dir,
        cache_only=False,
        velocity_step=float(search["velocity_step_px_day"]),
        reference_epoch=float(scan_metrics["reference_epoch_btjd"]),
        min_speed=float(search["speed_range_px_day"][0]),
        max_speed=float(search["speed_range_px_day"][1]),
        parallactic_cone_deg=float(search["parallactic_cone_deg"]),
        oriented_velocity_grid=settings["oriented_velocity_grid"],
        ephemeris_step_hours=settings["ephemeris_step_hours"],
    )
    validate_observer_path_lineage(scan_metrics, context)
    return scan_metrics, source, wcs, numerator, inverse_variance, weights, context


def response_input_identity(scan_metrics_path, fits_path, gaia_cache_path, residual_cache_path, candidate_rank,
                            velocity_step, velocity_halfwidth, rho_min, rho_max, rho_step,
                            candidate_population="consistency_filtered"):
    return {
        "response_code_fingerprint": scan_code_fingerprint(Path(__file__).resolve()),
        "scan_metrics_sha256": sha256_file(scan_metrics_path),
        "fits_sha256": sha256_file(fits_path),
        "gaia_cache_sha256": sha256_file(gaia_cache_path),
        "residual_cache_sha256": sha256_file(residual_cache_path),
        "candidate_rank": int(candidate_rank),
        "candidate_population": candidate_population,
        "velocity_step_px_day": float(velocity_step),
        "velocity_halfwidth_px_day": float(velocity_halfwidth),
        "rho_min_au": float(rho_min),
        "rho_max_au": float(rho_max),
        "rho_step_au": float(rho_step),
    }


def response_artifact_matches(path, identity):
    path = Path(path)
    if not path.exists():
        return False
    try:
        artifact = json.loads(path.read_text())
    except json.JSONDecodeError:
        return False
    return artifact.get("schema") == "astro-moving-followup-tracklet-response-v1" and artifact.get("inputs") == identity


def write_stable_response(payload, path):
    path = Path(path)
    if path.exists():
        try:
            existing = json.loads(path.read_text())
        except json.JSONDecodeError:
            existing = None
        if existing is not None:
            current = {key: value for key, value in existing.items() if key != "runtime_seconds"}
            new = {key: value for key, value in payload.items() if key != "runtime_seconds"}
            if current == new:
                return existing, False
    compact_write(payload, path)
    return payload, True


def emit_tracklet_response(scan_metrics_path, fits_path, gaia_cache_path, residual_cache_path, ephemeris_cache_dir,
                           out_path, candidate_rank=1, velocity_step=0.005, velocity_halfwidth=0.12,
                           rho_min=20.0, rho_max=160.0, rho_step=5.0, force=False,
                           candidate_population="consistency_filtered"):
    """Measure or reuse a lineage-bound local response artifact for one scan candidate."""
    scan_metrics_path = Path(scan_metrics_path)
    fits_path = Path(fits_path)
    out_path = Path(out_path)
    scan_metrics, _, _, numerator, inverse_variance, weights, context = load_scan_inputs(
        scan_metrics_path, fits_path, gaia_cache_path, residual_cache_path, ephemeris_cache_dir,
    )
    # The Gaia loader may create or replace the cone cache for this field.  Hash
    # it only after loading so first-run responses and replacement caches are
    # bound to the catalog actually used below.
    identity = response_input_identity(
        scan_metrics_path, fits_path, gaia_cache_path, residual_cache_path, candidate_rank,
        velocity_step, velocity_halfwidth, rho_min, rho_max, rho_step,
        candidate_population=candidate_population,
    )
    if not force and response_artifact_matches(out_path, identity):
        return json.loads(out_path.read_text()), False
    detection = production_detection(
        scan_metrics, candidate_rank=candidate_rank, candidate_population=candidate_population,
    )
    rho_grid = np.arange(float(rho_min), float(rho_max) + float(rho_step) / 2.0, float(rho_step))
    payload = blind_search.json_ready({
        "schema": "astro-moving-followup-tracklet-response-v1",
        "generated_by": "experiments/tess-tno2-sector19/moving_followup_response.py",
        "inputs": identity,
        "detection": detection,
        "velocity_response": velocity_response(
            detection, scan_metrics, numerator, inverse_variance, weights, context,
            step=velocity_step, halfwidth=velocity_halfwidth,
        ),
        "fixed_physical_distance_profile": fixed_physical_distance_profile(
            detection, scan_metrics, numerator, inverse_variance, weights, context, rho_grid,
        ),
        "scan_marginalized_distance_profile": scan_marginalized_distance_profile(
            detection, numerator, inverse_variance, weights, context, rho_grid,
        ),
        "interpretation": {
            "velocity_response_is_local_not_posterior": True,
            "fixed_physical_profile_holds_linear_velocity_nuisance_fixed": True,
            "standalone_single_sector_distance_estimate_requires_explicit_prior": True,
        },
        "limitations": [
            "local quadratic widths are linearized scan-response diagnostics, not calibrated posterior covariance",
            "the scan-marginalized rho profile re-maximizes scan linear velocity at fixed reference position and is a nonlinear-path diagnostic, not a formal distance likelihood",
            "reference-position uncertainty is not jointly profiled",
        ],
    })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    return write_stable_response(payload, out_path)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan-metrics", type=Path, required=True)
    parser.add_argument("--fits", type=Path, required=True)
    parser.add_argument("--gaia-cache", type=Path, required=True)
    parser.add_argument("--residual-cache", type=Path, required=True)
    parser.add_argument("--ephemeris-cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--candidate-rank", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    payload, recomputed = emit_tracklet_response(
        args.scan_metrics, args.fits, args.gaia_cache, args.residual_cache, args.ephemeris_cache,
        args.out, candidate_rank=args.candidate_rank, force=args.force,
    )
    print(json.dumps({
        "out": str(args.out),
        "recomputed": recomputed,
        "velocity_sigma_px_day": payload["velocity_response"]["linearized_sigma_px_day"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
