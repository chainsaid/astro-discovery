"""Post-selection quadratic-path refinement for blind TESS candidates.

Candidate discovery remains the frozen linear blind scan.  This module only
refines the astrometry/mean motion of an already selected candidate against the
same residual images, adding quadratic time terms that approximate curvature
from parallax and orbital motion.  It is deliberately not represented as the
full curve-aware blind survey: it is the measurement refinement step needed by
Lambert linking and orbit fitting in this benchmark.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from numba import njit
from scipy.optimize import minimize

import blind_search
from gaia_pilot import load_residuals, quality_bins
from tess_ephemeris import TessEphemeris


@njit(cache=True)
def bilinear_value(image, x, y):
    ny, nx = image.shape
    x0 = int(np.floor(x))
    y0 = int(np.floor(y))
    if x0 < 0 or y0 < 0 or x0 + 1 >= nx or y0 + 1 >= ny:
        return np.nan
    fx = x - x0
    fy = y - y0
    return ((1.0 - fy) * ((1.0 - fx) * image[y0, x0] + fx * image[y0, x0 + 1]) +
            fy * ((1.0 - fx) * image[y0 + 1, x0] + fx * image[y0 + 1, x0 + 1]))


def path_mean(data, weights, tau, parameters):
    x0, y0, vx, vy, ax, ay = parameters
    total = 0.0
    coverage = 0.0
    for image, weight, dt in zip(data, weights, tau):
        x = x0 + vx * dt + 0.5 * ax * dt**2
        y = y0 + vy * dt + 0.5 * ay * dt**2
        value = bilinear_value(image, x, y)
        if np.isfinite(value):
            total += weight * value
            coverage += weight
    if coverage < 0.9 * np.sum(weights):
        return np.nan
    return float(total / coverage)


def exact_path_mean(data, weights, tau, parameters, base_dx, base_dy, reference_rho, pixel_scale_deg):
    """Mean flux along trial-linear motion plus exact nonlinear observer parallax."""
    x0, y0, vx, vy = parameters
    speed = float(np.hypot(vx, vy))
    rho = blind_search.circular_distance_from_speed(speed, pixel_scale_deg)
    scale = float(reference_rho) / rho
    total = 0.0
    coverage = 0.0
    for index, (image, weight, dt) in enumerate(zip(data, weights, tau)):
        x = x0 + vx * dt + base_dx[index] * scale
        y = y0 + vy * dt + base_dy[index] * scale
        value = bilinear_value(image, x, y)
        if np.isfinite(value):
            total += weight * value
            coverage += weight
    if coverage < 0.9 * np.sum(weights):
        return np.nan
    return float(total / coverage)


def refine_exact_candidate(data, weights, tau, candidate, observer_path, pixel_scale_deg, max_velocity_shift=0.12, max_position_shift=1.5):
    """Refine an already selected candidate on exact spacecraft-parallax paths.

    This deliberately has no free quadratic acceleration: speed selects the
    circular-orbit distance used by the scan, and the nonlinear spacecraft
    parallax residual is scaled by inverse distance.
    """
    start = np.array([
        float(candidate["x"]), float(candidate["y"]),
        float(candidate["vx"]), float(candidate["vy"]),
    ])
    base_dx, base_dy = observer_path.trial_offsets(tau, [observer_path.reference_rho])
    base_dx = base_dx[:, 0]
    base_dy = base_dy[:, 0]
    bounds = [
        (start[0] - max_position_shift, start[0] + max_position_shift),
        (start[1] - max_position_shift, start[1] + max_position_shift),
        (start[2] - max_velocity_shift, start[2] + max_velocity_shift),
        (start[3] - max_velocity_shift, start[3] + max_velocity_shift),
    ]

    def objective(parameters):
        value = exact_path_mean(
            data, weights, tau, parameters, base_dx, base_dy,
            observer_path.reference_rho, pixel_scale_deg,
        )
        if not np.isfinite(value):
            return 1e6
        return -value

    optimum = minimize(
        objective,
        start,
        method="Powell",
        bounds=bounds,
        options={"maxiter": 500, "xtol": 1e-4, "ftol": 1e-5},
    )
    parameters = np.array(optimum.x if np.isfinite(optimum.fun) else start, dtype=float)
    speed = float(np.hypot(parameters[2], parameters[3]))
    rho = blind_search.circular_distance_from_speed(speed, pixel_scale_deg)
    scale = observer_path.reference_rho / rho
    dx = parameters[2] * tau + base_dx * scale
    dy = parameters[3] * tau + base_dy * scale
    cx, cy = blind_search.fit_quadratic_path(np.vstack([dx, dy]).T, tau, weights=weights)
    refined_mean = exact_path_mean(
        data, weights, tau, parameters, base_dx, base_dy,
        observer_path.reference_rho, pixel_scale_deg,
    )
    initial_mean = exact_path_mean(
        data, weights, tau, start, base_dx, base_dy,
        observer_path.reference_rho, pixel_scale_deg,
    )
    dt_min = float(np.min(tau))
    dt_max = float(np.max(tau))
    span = dt_max - dt_min
    end_scale = scale
    dx_start = parameters[2] * dt_min + float(observer_path.residual_x_spline(dt_min)) * end_scale
    dx_end = parameters[2] * dt_max + float(observer_path.residual_x_spline(dt_max)) * end_scale
    dy_start = parameters[3] * dt_min + float(observer_path.residual_y_spline(dt_min)) * end_scale
    dy_end = parameters[3] * dt_max + float(observer_path.residual_y_spline(dt_max)) * end_scale
    mean_vx = (dx_end - dx_start) / span
    mean_vy = (dy_end - dy_start) / span
    return {
        "x": float(parameters[0]),
        "y": float(parameters[1]),
        "vx": float(parameters[2]),
        "vy": float(parameters[3]),
        "mean_vx": float(mean_vx),
        "mean_vy": float(mean_vy),
        "quadratic_x_px_day2": float(cx[2]),
        "quadratic_y_px_day2": float(cy[2]),
        "circular_distance_au": float(rho),
        "exact_path_model": "linear trial motion plus exact tabulated spacecraft-parallax residual scaled by inverse circular-orbit distance",
        "initial_path_mean": float(initial_mean),
        "refined_path_mean": float(refined_mean),
        "mean_improvement": float(refined_mean - initial_mean),
        "optimizer": {
            "success": bool(optimum.success),
            "message": str(optimum.message),
            "objective": float(optimum.fun),
            "evaluations": int(optimum.nfev),
        },
    }


def segment_path_means(data, weights, tau, parameters, count=6):
    masks = blind_search.segment_masks(tau, count=count)
    rows = []
    for index, mask in enumerate(masks):
        rows.append({
            "segment": index,
            "frames": int(np.count_nonzero(mask)),
            "mean": path_mean(data[mask], weights[mask], tau[mask], parameters),
        })
    flux = np.array([row["mean"] for row in rows], dtype=float)
    finite = np.isfinite(flux)
    if np.count_nonzero(finite) < 2:
        chi2 = None
    else:
        variance = np.var(flux[finite])
        chi2 = float(variance / max(np.mean(flux[finite])**2, 1e-12))
    return rows, chi2


def refine_candidate(data, weights, tau, candidate, max_velocity_shift=0.12, max_position_shift=1.5, max_acceleration=0.012, modeled_acceleration_window=0.002):
    start = np.array([
        float(candidate["x"]), float(candidate["y"]),
        float(candidate["vx"]), float(candidate["vy"]),
        float(candidate.get("ax", candidate.get("quadratic_x_px_day2", 0.0))),
        float(candidate.get("ay", candidate.get("quadratic_y_px_day2", 0.0))),
    ])
    has_modeled_curvature = "ax" in candidate or "ay" in candidate or "quadratic_x_px_day2" in candidate
    acceleration_window = modeled_acceleration_window if has_modeled_curvature else max_acceleration
    bounds = [
        (start[0] - max_position_shift, start[0] + max_position_shift),
        (start[1] - max_position_shift, start[1] + max_position_shift),
        (start[2] - max_velocity_shift, start[2] + max_velocity_shift),
        (start[3] - max_velocity_shift, start[3] + max_velocity_shift),
        (start[4] - acceleration_window, start[4] + acceleration_window),
        (start[5] - acceleration_window, start[5] + acceleration_window),
    ]

    def objective(parameters):
        value = path_mean(data, weights, tau, parameters)
        if not np.isfinite(value):
            return 1e6
        return -value

    optimum = minimize(
        objective,
        start,
        method="Powell",
        bounds=bounds,
        options={"maxiter": 700, "xtol": 1e-4, "ftol": 1e-5},
    )
    parameters = np.array(optimum.x if np.isfinite(optimum.fun) else start, dtype=float)
    refined_mean = path_mean(data, weights, tau, parameters)
    initial_mean = path_mean(data, weights, tau, start)
    segments, normalized_variance = segment_path_means(data, weights, tau, parameters)
    return {
        "x": float(parameters[0]),
        "y": float(parameters[1]),
        "vx": float(parameters[2]),
        "vy": float(parameters[3]),
        "quadratic_x_px_day2": float(parameters[4]),
        "quadratic_y_px_day2": float(parameters[5]),
        "initial_path_mean": float(initial_mean),
        "refined_path_mean": float(refined_mean),
        "mean_improvement": float(refined_mean - initial_mean),
        "acceleration_window_px_day2": float(acceleration_window),
        "segment_means": segments,
        "segment_normalized_variance": normalized_variance,
        "optimizer": {
            "success": bool(optimum.success),
            "message": str(optimum.message),
            "objective": float(optimum.fun),
            "evaluations": int(optimum.nfev),
        },
    }


def sky_position_and_rate(wcs, refined, slope_offset=0.0):
    ra, dec = wcs.pixel_to_world_values(refined["x"], refined["y"])
    # Orbit linking compares the sector-mean sky motion, not the instantaneous
    # reference-epoch coefficient of a quadratic path.
    if "mean_vx" in refined and "mean_vy" in refined:
        mean_vx, mean_vy = refined["mean_vx"], refined["mean_vy"]
    else:
        mean_vx, mean_vy = blind_search.mean_motion_velocity(refined, slope_offset)
        refined["mean_vx"], refined["mean_vy"] = float(mean_vx), float(mean_vy)
    half_step = 0.25
    x_before = refined["x"] - mean_vx * half_step
    y_before = refined["y"] - mean_vy * half_step
    x_after = refined["x"] + mean_vx * half_step
    y_after = refined["y"] + mean_vy * half_step
    ra_before, dec_before = wcs.pixel_to_world_values(x_before, y_before)
    ra_after, dec_after = wcs.pixel_to_world_values(x_after, y_after)
    dra = ((float(ra_after) - float(ra_before) + 180.0) % 360.0 - 180.0) / (2.0 * half_step)
    ddec = (float(dec_after) - float(dec_before)) / (2.0 * half_step)
    return {
        "ra_deg": float(ra),
        "dec_deg": float(dec),
        "dra_deg_day": float(dra),
        "ddec_deg_day": float(ddec),
    }


def observation_from_refinement(label, metrics, refined, wcs=None):
    from orbit_fit import SkyObservation

    sky = refined.get("sky") if wcs is None else sky_position_and_rate(wcs, refined)
    if sky is None:
        raise ValueError("refined measurement lacks sky coordinates")
    return SkyObservation(
        label=label,
        jd=float(metrics["reference_epoch_btjd"]) + 2457000.0,
        ra_deg=sky["ra_deg"],
        dec_deg=sky["dec_deg"],
        dra_deg_day=sky["dra_deg_day"],
        ddec_deg_day=sky["ddec_deg_day"],
    )


def load_candidate_metrics(fits_path, metrics_path, gaia_cache=None, residual_cache=None):
    metrics_path = Path(metrics_path)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if gaia_cache is None:
        gaia_cache = metrics_path.parent / "gaia-dr3-cache.ecsv"
    if residual_cache is None:
        residual_cache = metrics_path.parent / "gaia-residual-cache.npz"
    source, wcs, meta, residuals, coefficients = load_residuals(
        Path(fits_path), Path(gaia_cache), Path(residual_cache), bin_hours=metrics.get("bin_hours", 3.0)
    )
    use_bins, _ = quality_bins(residuals, coefficients)
    tm = source.time[use_bins]
    data, weights, _ = blind_search.prepare_search_frames(residuals[use_bins], tm)
    reference_epoch = float(metrics["reference_epoch_btjd"])
    tau = tm - reference_epoch
    return metrics, wcs, data, weights, tau


def candidate_from_production_chain(metrics, production_chain_metrics):
    """Select the exact scan candidate whose position was chosen by the blind production chain."""
    sector = metrics.get("sector")
    if sector is None:
        raise ValueError("scan metrics contain no sector identifier")
    epoch = f"s{int(sector)}"
    chain = production_chain_metrics.get("top_physical_chain")
    if not chain:
        raise ValueError("production-chain metrics contain no top_physical_chain")
    try:
        expected = chain["epoch_positions"][epoch]
        chain_rank = int(chain["epoch_ranks"][epoch])
    except KeyError as exc:
        raise ValueError(f"production chain has no candidate for {epoch}") from exc
    candidates = metrics.get("forward_time", {}).get("clustered_candidates", [])
    matches = [
        row for row in candidates
        if abs(float(row["x"]) - float(expected["x"])) <= 1e-6
        and abs(float(row["y"]) - float(expected["y"])) <= 1e-6
    ]
    if len(matches) != 1:
        raise ValueError(f"scan metrics contain {len(matches)} candidates at the production-chain position for {epoch}")
    candidate = dict(matches[0])
    candidate["epoch"] = epoch
    candidate["production_chain_epoch_rank"] = chain_rank
    candidate["production_chain_physical_rank"] = int(chain.get("physical_chain_rank", 0))
    candidate["selection"] = "blind-production-chain-position"
    return candidate


def refine_from_metrics(fits_path, metrics_path, rank=None, production_chain_metrics_path=None, gaia_cache=None, residual_cache=None, ephemeris_cache=None, ephemeris_step_hours=3.0, ephemeris_cache_only=False):
    metrics, wcs, data, weights, tau = load_candidate_metrics(
        fits_path, metrics_path, gaia_cache=gaia_cache, residual_cache=residual_cache
    )
    chain_path = None
    if rank is not None:
        candidate = next(
            row for row in metrics["forward_time"]["clustered_candidates"]
            if int(row["rank"]) == int(rank)
        )
        candidate = dict(candidate)
        candidate["selection"] = "legacy-manual-rank"
    else:
        chain_path = Path(production_chain_metrics_path or "production-chain-validation-metrics.json")
        production_chain_metrics = json.loads(chain_path.read_text(encoding="utf-8"))
        candidate = candidate_from_production_chain(metrics, production_chain_metrics)
    if metrics.get("exact_observer_path") is not None:
        reference_jd = float(metrics["reference_epoch_btjd"]) + 2457000.0
        ephemeris_half_span = float(np.max(np.abs(tau)) + 1.0)
        ephemeris = TessEphemeris.load(
            reference_jd - ephemeris_half_span,
            reference_jd + ephemeris_half_span,
            cache_dir=ephemeris_cache or (Path(__file__).resolve().parent / "tess-ephemeris-cache"),
            step_hours=ephemeris_step_hours,
            cache_only=ephemeris_cache_only,
        )
        observer_path = blind_search.SectorObserverPath(
            wcs,
            metrics["reference_epoch_btjd"],
            data.shape[1:],
            tau,
            weights,
            observer_position_at=ephemeris.position_equatorial,
        )
        refined = refine_exact_candidate(
            data, weights, tau, candidate, observer_path,
            float(metrics["pixel_scale_deg"]),
        )
    else:
        refined = refine_candidate(data, weights, tau, candidate)
    slope_offset = blind_search.quadratic_slope_offset(tau, weights)
    refined["quadratic_velocity_slope_offset_days"] = float(slope_offset)
    refined["time_offset_range_days"] = [float(np.min(tau)), float(np.max(tau))]
    refined["rate_half_step_day"] = float((np.max(tau) - np.min(tau)) / 2.0)
    refined["sky"] = sky_position_and_rate(wcs, refined, slope_offset=slope_offset)
    refined["schema"] = "tno2-curve-refine-v2-lineage" if candidate.get("selection") == "blind-production-chain-position" else "tno2-curve-refine-v1"
    refined["input_candidate"] = candidate
    if candidate.get("selection") == "blind-production-chain-position":
        refined["candidate_lineage"] = {
            "production_chain_metrics": str(chain_path),
            "selection": candidate["selection"],
            "epoch": candidate["epoch"],
            "production_chain_epoch_rank": candidate["production_chain_epoch_rank"],
            "physical_chain_rank": candidate["production_chain_physical_rank"],
            "scan_rank_in_exact_curve_scan": candidate.get("rank"),
        }
    refined["reference_epoch_btjd"] = metrics["reference_epoch_btjd"]
    return refined


def json_ready(value):
    return blind_search.json_ready(value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("fits", type=Path)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("--rank", type=int, default=None, help="legacy manual rank override; omit to use the blind production-chain position")
    parser.add_argument("--production-chain-metrics", type=Path, default=Path("production-chain-validation-metrics.json"))
    parser.add_argument("--gaia-cache", type=Path, default=None)
    parser.add_argument("--residual-cache", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--ephemeris-cache", type=Path, default=None)
    parser.add_argument("--ephemeris-step-hours", type=float, default=3.0)
    parser.add_argument("--ephemeris-cache-only", action="store_true")
    args = parser.parse_args()

    refined = refine_from_metrics(
        args.fits,
        args.metrics,
        rank=args.rank,
        production_chain_metrics_path=args.production_chain_metrics,
        gaia_cache=args.gaia_cache,
        residual_cache=args.residual_cache,
        ephemeris_cache=args.ephemeris_cache,
        ephemeris_step_hours=args.ephemeris_step_hours,
        ephemeris_cache_only=args.ephemeris_cache_only,
    )
    output = json.dumps(json_ready(refined), separators=(",", ":"), allow_nan=False) + "\n"
    if args.out is not None:
        args.out.write_text(output, encoding="utf-8")
    print(output, flush=True)


if __name__ == "__main__":
    main()
