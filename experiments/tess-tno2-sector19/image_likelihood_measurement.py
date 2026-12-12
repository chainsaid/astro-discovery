"""Image-level matched-filter astrometric measurements for TESS candidates.

This evaluates the exact curve-aware matched-filter score on a small quadratic
design around a selected candidate. The fitted score-surface Hessian gives a
covariance in reference-pixel position and rate, including their shared error
covariance, rather than assigning independent ad hoc position/rate sigmas.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from astropy.wcs import WCS
from astropy.io import fits

import blind_search
from gaia_pilot import load_residuals, quality_bins
from gaia_starfield import EPSF_SOLVER_RANK_REVEALING
from matched_filter_scan import (
    fixed_positions_exact_matched_values_gpu,
    prepare_matched_filter_frames,
)
from tess_ephemeris import TessEphemeris
from orbit_fit import SkyObservation, json_ready
from production_chain_validation import CHAIN_SCHEMA, SCAN_SCHEMA, validate_scan_fits_identity


def quadratic_design(step_xy=0.5, step_v=0.04):
    steps = np.array([step_xy, step_xy, step_v, step_v], dtype=float)
    rows = [np.zeros(4)]
    for axis in range(4):
        for sign in (-1.0, 1.0):
            row = np.zeros(4)
            row[axis] = sign * steps[axis]
            rows.append(row)
    for i in range(4):
        for j in range(i + 1, 4):
            for signs in ((1.0, 1.0), (1.0, -1.0)):
                row = np.zeros(4)
                row[i] = signs[0] * steps[i]
                row[j] = signs[1] * steps[j]
                rows.append(row)
    return np.array(rows, dtype=float)


def fit_score_quadratic(offsets, scores):
    offsets = np.asarray(offsets, dtype=float)
    scores = np.asarray(scores, dtype=float)
    finite = np.isfinite(scores)
    if not finite[0]:
        raise ValueError("center score is not finite at the required scan coverage")
    offsets = offsets[finite]
    scores = scores[finite]
    if len(scores) < 15:
        raise ValueError(f"only {len(scores)} finite quadratic score samples remain")
    # For a normalized Gaussian score z, negative log likelihood is z^2 / 2.
    q = 0.5 * scores ** 2
    columns = [np.ones(len(offsets))]
    columns.extend(offsets[:, i] for i in range(4))
    columns.extend(-0.5 * offsets[:, i] ** 2 for i in range(4))
    for i in range(4):
        for j in range(i + 1, 4):
            columns.append(-offsets[:, i] * offsets[:, j])
    design = np.column_stack(columns)
    design_rank = int(np.linalg.matrix_rank(design))
    if design_rank < design.shape[1]:
        raise ValueError(f"finite quadratic score samples are rank deficient ({design_rank}/{design.shape[1]})")
    coefficients, *_ = np.linalg.lstsq(design, q, rcond=None)
    gradient = coefficients[1:5]
    hessian = np.diag(coefficients[5:9])
    index = 9
    for i in range(4):
        for j in range(i + 1, 4):
            hessian[i, j] = coefficients[index]
            hessian[j, i] = coefficients[index]
            index += 1
    eigenvalues = np.linalg.eigvalsh(hessian)
    positive_definite = bool(np.all(eigenvalues > 0.0))
    if not positive_definite:
        floor = max(1e-8, float(np.max(eigenvalues)) * 1e-6)
        eigvec = np.linalg.eigh(hessian)[1]
        hessian = (eigvec * np.maximum(eigenvalues, floor)) @ eigvec.T
    covariance = np.linalg.inv(hessian)
    correction = covariance @ gradient
    return {
        "center_loglike_scale": float(coefficients[0]),
        "gradient": gradient,
        "hessian": hessian,
        "covariance": covariance,
        "peak_correction": correction,
        "positive_definite_before_floor": positive_definite,
        "min_hessian_eigenvalue_before_floor": float(np.min(eigenvalues)),
        "design_condition_number": float(np.linalg.cond(design)),
        "finite_score_count": int(len(scores)),
        "dropped_nonfinite_score_count": int(np.count_nonzero(~finite)),
    }


def pixel_measurement_transform(wcs, x, y):
    step = 0.5
    ra_x0, dec_x0 = wcs.pixel_to_world_values(x - step, y)
    ra_x1, dec_x1 = wcs.pixel_to_world_values(x + step, y)
    ra_y0, dec_y0 = wcs.pixel_to_world_values(x, y - step)
    ra_y1, dec_y1 = wcs.pixel_to_world_values(x, y + step)
    cosdec = np.cos(np.radians(float((dec_x0 + dec_x1 + dec_y0 + dec_y1) / 4.0)))
    dra_dx = (((float(ra_x1) - float(ra_x0) + 180.0) % 360.0 - 180.0) / (2 * step))
    ddec_dx = (float(dec_x1) - float(dec_x0)) / (2 * step)
    dra_dy = (((float(ra_y1) - float(ra_y0) + 180.0) % 360.0 - 180.0) / (2 * step))
    ddec_dy = (float(dec_y1) - float(dec_y0)) / (2 * step)
    angular = np.array([
        [dra_dx * cosdec, dra_dy * cosdec],
        [ddec_dx, ddec_dy],
    ], dtype=float)
    transform = np.zeros((4, 4))
    transform[:2, :2] = angular * 3600.0
    transform[2:, 2:] = angular
    return transform

def scan_reconstruction_settings(scan_metrics, ephemeris_step_hours=3.0):
    """Return the image/scan settings needed to rebuild a scan-consistent measurement context."""
    domain = scan_metrics.get("search_domain", {}) or {}
    speed_range = domain.get("speed_range_px_day", [1.0, 6.0])
    rejection = scan_metrics.get("scattered_light_rejection", {}) or {}
    matched_filter = scan_metrics.get("matched_filter", {}) or {}
    return {
        "bin_hours": float(scan_metrics.get("bin_hours", 3.0)),
        "background_outlier_sigma": float(rejection.get("sigma", 3.0)),
        "filter_sigma": float(matched_filter.get("filter_sigma_px", 0.8)),
        "velocity_step": float(domain.get("velocity_step_px_day", 0.04)),
        "min_speed": float(speed_range[0]),
        "max_speed": float(speed_range[1]),
        "parallactic_cone_deg": float(domain.get("parallactic_cone_deg", 30.0)),
        "ephemeris_step_hours": float(scan_metrics.get("ephemeris_step_hours", ephemeris_step_hours)),
        "epsf_solver": str(scan_metrics.get("epsf_solver", EPSF_SOLVER_RANK_REVEALING)),
    }



def prepare_context(fits_path, gaia_cache, residual_cache, ephemeris_cache, ephemeris_cache_only=True, settings=None):
    settings = dict(settings or {})
    source, wcs, meta, residuals, coefficients = load_residuals(
        fits_path, gaia_cache, residual_cache, bin_hours=settings.get("bin_hours", 3.0),
        epsf_solver=settings.get("epsf_solver", EPSF_SOLVER_RANK_REVEALING),
    )
    use_bins, rejection_meta = quality_bins(
        residuals, coefficients,
        background_sigma=settings.get("background_outlier_sigma", 3.0),
    )
    tm = source.time[use_bins]
    numerator, inverse_variance, weights, noise_scale, filter_meta = prepare_matched_filter_frames(
        residuals[use_bins], tm,
        filter_sigma=settings.get("filter_sigma", 0.8),
    )
    reference_epoch = float(np.median(source.time))
    tau = tm - reference_epoch
    reference_jd = reference_epoch + 2457000.0
    half_span = float(np.max(np.abs(tau)) + 1.0)
    ephemeris = TessEphemeris.load(
        reference_jd - half_span, reference_jd + half_span,
        cache_dir=ephemeris_cache, step_hours=settings.get("ephemeris_step_hours", 3.0), cache_only=ephemeris_cache_only,
    )
    geometry = blind_search.parallax_geometry(
        wcs, reference_epoch, numerator.shape[1:], observer_position_at=ephemeris.position_equatorial,
        fit_offsets=tau, fit_weights=weights,
    )
    scale = blind_search.pixel_scale_deg(wcs, numerator.shape[1:])
    velocity_step = settings.get("velocity_step", 0.04)
    vxs_all, vys_all = blind_search.velocity_grid(-6.0, 0.0, velocity_step, -3.2, 3.2, velocity_step)
    domain_all = blind_search.cone_domain(
        vxs_all, vys_all, geometry["parallax_direction_px_day"],
        min_speed=settings.get("min_speed", 1.0),
        max_speed=settings.get("max_speed", 6.0),
        max_angle_deg=settings.get("parallactic_cone_deg", 30.0),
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
    return {
        "source": source,
        "wcs": wcs,
        "meta": meta,
        "numerator": numerator,
        "inverse_variance": inverse_variance,
        "weights": weights,
        "tau": tau,
        "reference_epoch": reference_epoch,
        "pixel_scale_deg": scale,
        "vxs": vxs,
        "vys": vys,
        "dx_offsets": dx_offsets,
        "dy_offsets": dy_offsets,
        "observer_path": observer_path,
        "distances_au": distances,
        "rejection_meta": rejection_meta,
    }


def candidate_near_truth(truth_score_metrics):
    matches = truth_score_metrics.get("two_stage_matches") or truth_score_metrics.get("candidate_matches")
    if not matches:
        raise ValueError("truth-score metrics contain no post-selection benchmark matches")
    match = min(matches, key=lambda row: row["position_error_px"])
    return {
        "x": float(match["x"]),
        "y": float(match["y"]),
        "vx": float(match["vx"]),
        "vy": float(match["vy"]),
        "rank": int(match.get("rank", 0)),
    }


class MissingPhysicalChainError(ValueError):
    """Raised when the production chain does not contain the requested physical rank."""


def select_physical_chain(production_chain_metrics, physical_chain_rank=1):
    """Return one ranked physical chain without using benchmark truth."""
    physical_chain_rank = int(physical_chain_rank)
    if physical_chain_rank < 1:
        raise ValueError("physical_chain_rank must be positive")
    chains = production_chain_metrics.get("top_physical_chains") or []
    if chains:
        matches = [row for row in chains if int(row.get("physical_chain_rank", -1)) == physical_chain_rank]
        if len(matches) == 1:
            return matches[0]
    elif physical_chain_rank == 1 and production_chain_metrics.get("top_physical_chain"):
        return production_chain_metrics["top_physical_chain"]
    raise MissingPhysicalChainError(f"production-chain metrics do not contain exactly one physical chain rank {physical_chain_rank}")


def candidate_from_production_chain(scan_metrics, production_chain_metrics, physical_chain_rank=1, epoch_label=None):
    """Select the exact raw-scan candidate already chosen by a blind production chain."""
    if epoch_label is None:
        sector = scan_metrics.get("sector")
        if sector is None:
            raise ValueError("scan metrics contain no sector identifier")
        epoch = f"s{int(sector)}"
    else:
        epoch = str(epoch_label)
    chain = select_physical_chain(production_chain_metrics, physical_chain_rank)
    try:
        rank = int(chain["epoch_ranks"][epoch])
        expected = chain["epoch_positions"][epoch]
    except KeyError as exc:
        raise ValueError(f"production chain has no candidate for {epoch}") from exc
    candidates = scan_metrics.get("post_selection_consistency_filtered_candidates")
    if not candidates:
        raise ValueError("scan metrics contain no consistency-filtered production candidates")
    matches = [row for row in candidates if int(row.get("rank", -1)) == rank]
    if len(matches) != 1:
        raise ValueError(f"scan metrics contain {len(matches)} production candidates with rank {rank}")
    match = matches[0]
    if abs(float(match["x"]) - float(expected["x"])) > 1e-6 or abs(float(match["y"]) - float(expected["y"])) > 1e-6:
        raise ValueError(
            f"production chain/scan candidate mismatch for {epoch}: "
            f"rank {rank} scan=({match['x']},{match['y']}) chain=({expected['x']},{expected['y']})"
        )
    return {
        "x": float(match["x"]),
        "y": float(match["y"]),
        "vx": float(match["vx"]),
        "vy": float(match["vy"]),
        "rank": rank,
        "selection": "blind-production-chain",
        "epoch": epoch,
        "chain_rank": int(chain.get("chain_rank", 0)),
        "physical_chain_rank": int(chain.get("physical_chain_rank", 0)),
    }

def measurement_velocity_paths(context, velocities):
    """Build exact nonlinear observer-path offsets for continuous measurement velocities."""
    velocities = np.asarray(velocities, dtype=float).reshape(-1, 2)
    speeds = np.hypot(velocities[:, 0], velocities[:, 1])
    distances = np.array([
        blind_search.circular_distance_from_speed(speed, context["pixel_scale_deg"])
        for speed in speeds
    ])
    dx_offsets, dy_offsets = context["observer_path"].trial_offsets(context["tau"], distances)
    return velocities[:, 0], velocities[:, 1], dx_offsets, dy_offsets, distances



def nonlinear_endpoint_rate_correction(context, vx, vy, rate_half_step_day=None):
    velocity_index = int(np.argmin((context["vxs"] - float(vx)) ** 2 + (context["vys"] - float(vy)) ** 2))
    tau = np.asarray(context["tau"], dtype=float)
    if rate_half_step_day is None:
        minus_tau = float(tau[0])
        plus_tau = float(tau[-1])
    else:
        # The orbit model finite-differences rates over a symmetric window
        # centered on the reference epoch, even when retained scan frames do
        # not straddle that epoch evenly.
        minus_tau = -float(rate_half_step_day)
        plus_tau = float(rate_half_step_day)
    dt = plus_tau - minus_tau
    if dt <= 0.0:
        return np.zeros(2)
    if "observer_path" in context and "pixel_scale_deg" in context:
        distance = blind_search.circular_distance_from_speed(
            float(np.hypot(vx, vy)), context["pixel_scale_deg"]
        )
        dx_endpoints, dy_endpoints = context["observer_path"].trial_offsets(
            np.array([minus_tau, plus_tau]), np.array([distance])
        )
        dx_minus, dx_plus = float(dx_endpoints[0, 0]), float(dx_endpoints[1, 0])
        dy_minus, dy_plus = float(dy_endpoints[0, 0]), float(dy_endpoints[1, 0])
    else:
        dx = context["dx_offsets"][:, velocity_index]
        dy = context["dy_offsets"][:, velocity_index]
        dx_minus = float(np.interp(minus_tau, tau, dx))
        dx_plus = float(np.interp(plus_tau, tau, dx))
        dy_minus = float(np.interp(minus_tau, tau, dy))
        dy_plus = float(np.interp(plus_tau, tau, dy))
    return np.array([(dx_plus - dx_minus) / dt, (dy_plus - dy_minus) / dt])


def measure_candidate(context, candidate, noise_scale_factor, step_xy=0.5, step_v=0.04, max_recenterings=4, rate_half_step_day=None):
    offsets = quadratic_design(step_xy=step_xy, step_v=step_v)

    def evaluate_center(center):
        position_rows = np.array([
            [center[0] + row[0], center[1] + row[1]]
            for row in offsets
        ])
        velocity_rows = np.array([
            [center[2] + row[2], center[3] + row[3]]
            for row in offsets
        ])
        positions, position_inverse = np.unique(position_rows, axis=0, return_inverse=True)
        velocities, velocity_inverse = np.unique(velocity_rows, axis=0, return_inverse=True)
        vxs, vys, dx_offsets, dy_offsets, _ = measurement_velocity_paths(context, velocities)
        values = fixed_positions_exact_matched_values_gpu(
            context["numerator"], context["inverse_variance"], context["weights"], context["tau"],
            positions, vxs, vys, dx_offsets, dy_offsets,
        )[:, :, 0]
        scores = values[position_inverse, velocity_inverse] / noise_scale_factor
        return np.array(scores, dtype=float), [int(x) for x in velocity_inverse]

    started = time.time()
    center = np.array([float(candidate["x"]), float(candidate["y"]), float(candidate["vx"]), float(candidate["vy"])])
    recenterings = []
    scores = None
    velocity_indices = None
    for iteration in range(int(max_recenterings) + 1):
        scores, velocity_indices = evaluate_center(center)
        best_index = int(np.nanargmax(scores))
        if best_index == 0 or iteration == int(max_recenterings):
            break
        center = center + offsets[best_index]
        recenterings.append({
            "iteration": int(iteration),
            "offset_index": int(best_index),
            "offset": [float(x) for x in offsets[best_index]],
            "score": float(scores[best_index]),
        })
    fit = fit_score_quadratic(offsets, scores)
    correction = fit["peak_correction"]
    if np.max(np.abs(correction[:2])) > step_xy or np.max(np.abs(correction[2:])) > step_v:
        correction_flag = "clipped-to-center-because-quadratic-peak-left-design"
        correction = np.zeros(4)
    else:
        correction_flag = "inside-design"
    x_refined = float(center[0]) + float(correction[0])
    y_refined = float(center[1]) + float(correction[1])
    vx_linear = float(center[2]) + float(correction[2])
    vy_linear = float(center[3]) + float(correction[3])
    nonlinear_rate_correction = nonlinear_endpoint_rate_correction(context, vx_linear, vy_linear, rate_half_step_day=rate_half_step_day)
    vx_refined = vx_linear + float(nonlinear_rate_correction[0])
    vy_refined = vy_linear + float(nonlinear_rate_correction[1])
    covariance_pixels = fit["covariance"]
    transform = pixel_measurement_transform(context["wcs"], x_refined, y_refined)
    covariance_measurement = transform @ covariance_pixels @ transform.T
    covariance_measurement = 0.5 * (covariance_measurement + covariance_measurement.T)
    ra, dec = context["wcs"].pixel_to_world_values(x_refined, y_refined)
    ra1, dec1 = context["wcs"].pixel_to_world_values(x_refined + vx_refined, y_refined + vy_refined)
    dra = (float(ra1) - float(ra) + 180.0) % 360.0 - 180.0
    ddec = float(dec1) - float(dec)
    return {
        "x": float(x_refined),
        "y": float(y_refined),
        "vx": float(vx_refined),
        "vy": float(vy_refined),
        "vx_linear_trial": float(vx_linear),
        "vy_linear_trial": float(vy_linear),
        "nonlinear_observer_rate_correction_px_day": [float(x) for x in nonlinear_rate_correction],
        "rate_correction_half_step_day": None if rate_half_step_day is None else float(rate_half_step_day),
        "ra_deg": float(ra),
        "dec_deg": float(dec),
        "dra_deg_day": float(dra),
        "ddec_deg_day": float(ddec),
        "covariance_pixels": covariance_pixels,
        "covariance_measurement": covariance_measurement,
        "position_sigma_arcsec_marginal": [float(np.sqrt(covariance_measurement[0, 0])), float(np.sqrt(covariance_measurement[1, 1]))],
        "rate_sigma_deg_day_marginal": [float(np.sqrt(covariance_measurement[2, 2])), float(np.sqrt(covariance_measurement[3, 3]))],
        "quadratic_fit": {
            "positive_definite_before_floor": fit["positive_definite_before_floor"],
            "min_hessian_eigenvalue_before_floor": fit["min_hessian_eigenvalue_before_floor"],
            "design_condition_number": fit["design_condition_number"],
            "correction_status": correction_flag,
            "scores": scores,
            "offsets": offsets,
            "noise_scale_factor": float(noise_scale_factor),
            "recenterings": recenterings,
            "recentering_count": int(len(recenterings)),
        },
        "evaluation_seconds": float(time.time() - started),
    }


def observation_from_measurement(label, measurement, reference_epoch_btjd):
    return SkyObservation(
        label=label,
        jd=float(reference_epoch_btjd) + 2457000.0,
        ra_deg=float(measurement["ra_deg"]),
        dec_deg=float(measurement["dec_deg"]),
        dra_deg_day=float(measurement["dra_deg_day"]),
        ddec_deg_day=float(measurement["ddec_deg_day"]),
        measurement_covariance=measurement["covariance_measurement"],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("fits", type=Path)
    parser.add_argument("--scan-metrics", type=Path, required=True)
    parser.add_argument("--production-chain-metrics", type=Path, default=Path("production-chain-validation-metrics.json"))
    parser.add_argument("--physical-chain-rank", type=int, default=1)
    parser.add_argument(
        "--benchmark-truth-selected",
        action="store_true",
        help="legacy diagnostic only: select the scan match nearest benchmark truth instead of the blind production-chain candidate",
    )
    parser.add_argument("--benchmark-truth-score", type=Path, default=None)
    parser.add_argument("--gaia-cache", type=Path, default=Path("gaia-dr3-cache.ecsv"))
    parser.add_argument("--residual-cache", type=Path, default=Path("gaia-residual-cache.npz"))
    parser.add_argument("--ephemeris-cache", type=Path, default=Path("tess-ephemeris-cache"))
    parser.add_argument("--ephemeris-cache-only", action="store_true")
    parser.add_argument("--ephemeris-step-hours", type=float, default=3.0)
    parser.add_argument("--label", default="tess")
    parser.add_argument("--chain-epoch-label", default=None)
    parser.add_argument("--allow-missing-chain", action="store_true")
    parser.add_argument("--step-xy", type=float, default=0.5)
    parser.add_argument("--step-v", type=float, default=0.04)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    scan_bytes = args.scan_metrics.read_bytes()
    scan_metrics = json.loads(scan_bytes)
    scan_hash = hashlib.sha256(scan_bytes).hexdigest()
    fits_hash = None
    if args.benchmark_truth_selected:
        fits_hash = validate_scan_fits_identity(scan_metrics, args.fits, args.scan_metrics)
        if args.benchmark_truth_score is None:
            raise ValueError("--benchmark-truth-selected requires --benchmark-truth-score")
        truth_score_metrics = json.loads(args.benchmark_truth_score.read_text(encoding="utf-8"))
        candidate = candidate_near_truth(truth_score_metrics)
        candidate["selection"] = "benchmark-truth-nearest-match"
    else:
        if scan_metrics.get("schema") != SCAN_SCHEMA:
            raise ValueError("production measurement requires truth-free scan metrics")
        chain_bytes = args.production_chain_metrics.read_bytes()
        production_chain_metrics = json.loads(chain_bytes)
        if production_chain_metrics.get("schema") != CHAIN_SCHEMA:
            raise ValueError("production measurement requires a truth-free chain")
        sector = scan_metrics.get("sector")
        epoch = args.chain_epoch_label or (None if sector is None else f"s{int(sector)}")
        binding = production_chain_metrics.get("epoch_inputs", {}).get(epoch)
        if not isinstance(binding, dict):
            raise ValueError(f"production chain lacks a verified input binding for {epoch}; regenerate the chain")
        if binding.get("scan_metrics_sha256") != scan_hash:
            raise ValueError(f"production chain scan metrics hash does not match epoch {epoch}")
        try:
            candidate = candidate_from_production_chain(
                scan_metrics, production_chain_metrics,
                physical_chain_rank=args.physical_chain_rank,
                epoch_label=args.chain_epoch_label,
            )
        except MissingPhysicalChainError as exc:
            if not args.allow_missing_chain:
                raise
            output = {
                "schema": "tno2-image-measurement-v2-unavailable",
                "mode": "requested ranked physical blind production chain is absent; no image measurement performed",
                "status": "unavailable",
                "unavailable_reason": str(exc),
                "candidate_lineage": {
                    "scan_metrics": str(args.scan_metrics),
                    "production_chain_metrics": str(args.production_chain_metrics),
                    "selection": "blind-production-chain",
                    "epoch": epoch,
                    "scan_metrics_sha256": scan_hash,
                    "production_chain_sha256": hashlib.sha256(chain_bytes).hexdigest(),
                    "physical_chain_rank": int(args.physical_chain_rank),
                },
            }
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(json_ready(output), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
            print(json.dumps({"status": "unavailable", "physical_chain_rank": int(args.physical_chain_rank)}))
            return
        fits_hash = validate_scan_fits_identity(scan_metrics, args.fits, args.scan_metrics)
        if binding.get("fits_sha256") != fits_hash:
            raise ValueError(f"production chain FITS hash does not match epoch {epoch}")
    context = prepare_context(
        args.fits, args.gaia_cache, args.residual_cache, args.ephemeris_cache, args.ephemeris_cache_only,
        settings=scan_reconstruction_settings(scan_metrics, ephemeris_step_hours=args.ephemeris_step_hours),
    )
    measurement = measure_candidate(
        context, candidate, scan_metrics["noise_calibration"]["noise_scale_factor"],
        step_xy=args.step_xy, step_v=args.step_v,
    )
    observation = observation_from_measurement(args.label, measurement, scan_metrics["reference_epoch_btjd"])
    limitations = [
        "The score Hessian is a local Gaussian approximation and uses the empirical temporal-covariance scale factor; the deterministic nonlinear observer endpoint-rate correction is not propagated through the covariance transformation.",
    ]
    if args.benchmark_truth_selected:
        limitations.append(
            "This legacy diagnostic measurement is benchmark-target-selected and must not be used as blind candidate discovery evidence."
        )
    else:
        limitations.append(
            "The measurement seed is lineage-linked to a ranked physical blind production chain; benchmark truth remains post-selection scoring only."
        )
    output = {
        "schema": "tno2-image-measurement-v2-lineage",
        "mode": (
            "benchmark-target-selected legacy image-level measurement; quadratic score Hessian with shared position-rate covariance"
            if args.benchmark_truth_selected else
            "blind-chain-selected image-level matched-filter astrometric measurement; quadratic score Hessian with shared position-rate covariance"
        ),
        "candidate": candidate,
        "candidate_lineage": {
            "scan_metrics": str(args.scan_metrics),
            "production_chain_metrics": str(args.production_chain_metrics),
            "selection": candidate["selection"],
            "epoch": candidate.get("epoch"),
            "epoch_rank": candidate.get("rank"),
            "fits_sha256": fits_hash,
            "scan_metrics_sha256": scan_hash,
            "production_chain_sha256": None if args.benchmark_truth_selected else hashlib.sha256(chain_bytes).hexdigest(),
            "physical_chain_rank": candidate.get("physical_chain_rank"),
        },
        "measurement": measurement,
        "observation": observation.__dict__,
        "limitations": limitations,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(json_ready(output), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(json_ready({
        "candidate_rank": candidate["rank"],
        "position": [measurement["x"], measurement["y"]],
        "velocity": [measurement["vx"], measurement["vy"]],
        "position_sigma_arcsec_marginal": measurement["position_sigma_arcsec_marginal"],
        "rate_sigma_deg_day_marginal": measurement["rate_sigma_deg_day_marginal"],
        "positive_definite": measurement["quadratic_fit"]["positive_definite_before_floor"],
        "seconds": measurement["evaluation_seconds"],
    }), separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
