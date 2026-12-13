"""Raw-frame curve-aware injection–recovery through the matched-filter scan.

Injections are added to the raw binned TESS flux before subtracting the static
Gaia/ePSF model, temporal cleaning, exact spacecraft-parallax path scanning,
and candidate matching.  The static model coefficients are frozen at their
null-image values; faint moving injections are not expected to be fit as static
sky, and this approximation is recorded explicitly.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.special import erf
import blind_search
from gaia_pilot import load_residuals, quality_bins
from gaia_starfield import EPSF_SOLVER_RANK_REVEALING, get_psf_matrix, source_image_shape
from matched_filter_scan import (
    estimate_random_path_noise_scale,
    matched_random_path_calibration,
    paper_consistency_verdict,
    prepare_matched_filter_frames,
    run_exact_scan,
    summarize_matched_scan,
)
from tess_ephemeris import TessEphemeris


def pixel_integrated_gaussian(shape, centers_x, centers_y, total_flux, sigma_pix=0.8):
    yy, xx = np.indices(shape)
    image = np.zeros((len(centers_x), *shape), dtype=np.float64)
    scale = np.sqrt(2.0) * float(sigma_pix)
    for i, (cx, cy) in enumerate(zip(centers_x, centers_y)):
        px = 0.5 * (erf((xx + 0.5 - cx) / scale) - erf((xx - 0.5 - cx) / scale))
        py = 0.5 * (erf((yy + 0.5 - cy) / scale) - erf((yy - 0.5 - cy) / scale))
        image[i] = float(total_flux) * px * py
    return image


def reconstruct_static_models(source, coefficients):
    a, _, _, _, _ = get_psf_matrix(source, psf_size=11, factor=2)
    pixel_rows = int(np.prod(source_image_shape(source)))
    pixel_a = a[:pixel_rows]
    return (pixel_a @ coefficients.T).T.reshape((-1, *source.flux.shape[1:]))


def exact_context(wcs, shape, tm, weights, ephemeris_cache, cache_only=True, velocity_step=0.04, reference_epoch=None, min_speed=1.0, max_speed=6.0, parallactic_cone_deg=30.0, ephemeris_step_hours=3.0, oriented_velocity_grid=False):
    reference_epoch = float(np.median(tm)) if reference_epoch is None else float(reference_epoch)
    tau = tm - reference_epoch
    reference_jd = reference_epoch + 2457000.0
    half_span = float(np.max(np.abs(tau)) + 1.0)
    ephemeris = TessEphemeris.load(
        reference_jd - half_span, reference_jd + half_span,
        cache_dir=ephemeris_cache, cache_only=cache_only, step_hours=ephemeris_step_hours,
    )
    geometry = blind_search.parallax_geometry(
        wcs, reference_epoch, shape, observer_position_at=ephemeris.position_equatorial,
        fit_offsets=tau, fit_weights=weights,
    )
    pixel_scale = blind_search.pixel_scale_deg(wcs, shape)
    if oriented_velocity_grid:
        vxs_all, vys_all = blind_search.oriented_velocity_grid(
            geometry["parallax_direction_px_day"], min_speed, max_speed, parallactic_cone_deg, velocity_step,
        )
    else:
        vxs_all, vys_all = blind_search.velocity_grid(-6.0, 0.0, velocity_step, -3.2, 3.2, velocity_step)
    domain_all = blind_search.cone_domain(
        vxs_all, vys_all, geometry["parallax_direction_px_day"], min_speed=min_speed, max_speed=max_speed,
        max_angle_deg=parallactic_cone_deg,
    )
    indices = np.flatnonzero(domain_all)
    vxs = np.ascontiguousarray(vxs_all[indices])
    vys = np.ascontiguousarray(vys_all[indices])
    speeds = np.hypot(vxs, vys)
    distances = np.array([blind_search.circular_distance_from_speed(speed, pixel_scale) for speed in speeds])
    observer_path = blind_search.SectorObserverPath(
        wcs, reference_epoch, shape, tau, weights, observer_position_at=ephemeris.position_equatorial,
    )
    dx_offsets, dy_offsets = observer_path.trial_offsets(tau, distances)
    return {
        "reference_epoch": reference_epoch,
        "tau": tau,
        "weights": np.asarray(weights, dtype=float),
        "vxs": vxs,
        "vys": vys,
        "dx_offsets": dx_offsets,
        "dy_offsets": dy_offsets,
        "domain": np.ones(len(vxs), dtype=bool),
        "geometry": geometry,
        "observer_path": observer_path,
    }


class ScanArgs:
    cpu = False
    margin = 8
    gpu_chunk_size = 128


def scan_residuals(residuals, tm, context, noise_scale_factor=1.0, filter_sigma=0.8, return_scan=False):
    numerator, inverse_variance, weights, _, filter_meta = prepare_matched_filter_frames(residuals, tm, filter_sigma=filter_sigma)
    scan = run_exact_scan(
        numerator, inverse_variance, weights, context["tau"], context["vxs"], context["vys"],
        context["dx_offsets"], context["dy_offsets"], ScanArgs,
    )
    summary = summarize_matched_scan(
        scan, context["vxs"], context["vys"], context["domain"], noise_scale_factor=noise_scale_factor
    )
    if return_scan:
        return summary, numerator, inverse_variance, weights, scan
    return summary, numerator, inverse_variance, weights, filter_meta


def best_injection_match(candidates, truth, position_tolerance=2.0, velocity_tolerance=0.1):
    matches = []
    for candidate in candidates:
        position_error = float(np.hypot(candidate["x"] - truth["x"], candidate["y"] - truth["y"]))
        velocity_error = float(np.hypot(candidate["vx"] - truth["vx"], candidate["vy"] - truth["vy"]))
        matches.append({**candidate, "position_error_px": position_error, "velocity_error_px_per_day": velocity_error})
    valid = [
        row for row in matches
        if row["position_error_px"] <= position_tolerance and row["velocity_error_px_per_day"] <= velocity_tolerance
    ]
    if not valid:
        return None, matches
    return min(valid, key=lambda row: row["rank"]), matches


def inject_curve_source(raw_flux, context, x0, y0, vx, vy, total_flux):
    velocity_index = int(np.argmin((context["vxs"] - vx)**2 + (context["vys"] - vy)**2))
    tau = context["tau"]
    centers_x = float(x0) + float(vx) * tau + context["dx_offsets"][:, velocity_index]
    centers_y = float(y0) + float(vy) * tau + context["dy_offsets"][:, velocity_index]
    injection = pixel_integrated_gaussian(raw_flux.shape[1:], centers_x, centers_y, total_flux)
    return raw_flux + injection, {
        "velocity_grid_index": velocity_index,
        "grid_vx": float(context["vxs"][velocity_index]),
        "grid_vy": float(context["vys"][velocity_index]),
        "x_range": [float(np.min(centers_x)), float(np.max(centers_x))],
        "y_range": [float(np.min(centers_y)), float(np.max(centers_y))],
    }


def reconstruction_settings(scan_metrics_path=None):
    if scan_metrics_path is None:
        return {
            "bin_hours": 3.0,
            "background_outlier_sigma": 3.0,
            "filter_sigma": 0.8,
            "velocity_step": 0.04,
            "min_speed": 1.0,
            "max_speed": 6.0,
            "parallactic_cone_deg": 30.0,
            "ephemeris_step_hours": 3.0,
            "margin": 8,
            "noise_grid_count": 5,
            "noise_scale_factor": None,
            "calibrate_candidates": 10,
            "oriented_velocity_grid": False,
            "epsf_solver": EPSF_SOLVER_RANK_REVEALING,
        }
    metrics = json.loads(Path(scan_metrics_path).read_text(encoding="utf-8"))
    domain = metrics.get("search_domain", {}) or {}
    speed_range = domain.get("speed_range_px_day", [1.0, 6.0])
    rejection = metrics.get("scattered_light_rejection", {}) or {}
    matched_filter = metrics.get("matched_filter", {}) or {}
    noise_calibration = metrics.get("noise_calibration", {}) or {}
    noise_positions = noise_calibration.get("positions", []) or []
    inferred_noise_grid = int(round(len(noise_positions) ** 0.5)) if noise_positions else 5
    return {
        "bin_hours": float(metrics.get("bin_hours", 3.0)),
        "background_outlier_sigma": float(rejection.get("sigma", 3.0)),
        "filter_sigma": float(matched_filter.get("filter_sigma_px", 0.8)),
        "velocity_step": float(domain.get("velocity_step_px_day", 0.04)),
        "min_speed": float(speed_range[0]),
        "max_speed": float(speed_range[1]),
        "parallactic_cone_deg": float(domain.get("parallactic_cone_deg", 30.0)),
        "ephemeris_step_hours": float(metrics.get("ephemeris_step_hours", 3.0)),
        "margin": int(metrics.get("margin_px", 8)),
        "noise_grid_count": int(noise_calibration.get("grid_count", inferred_noise_grid)),
        "noise_scale_factor": None if noise_calibration.get("noise_scale_factor") is None else float(noise_calibration["noise_scale_factor"]),
        "calibrate_candidates": int(metrics.get("calibrate_candidates", 10)),
        "oriented_velocity_grid": domain.get("velocity_plane", "legacy-westward") == "oriented-parallax",
        "epsf_solver": str(metrics.get("epsf_solver", EPSF_SOLVER_RANK_REVEALING)),
    }


def track_coverage_fraction(context, inverse_variance, shape, x, y, velocity_index):
    """Null-image weighted fraction of frames where one exact track has positive inverse variance."""
    ny, nx = shape
    inverse_variance = np.asarray(inverse_variance, dtype=float)
    index = int(velocity_index)
    tau = context["tau"]
    weights = np.asarray(context["weights"], dtype=float)
    total_weight = float(np.sum(weights))
    if total_weight <= 0.0:
        raise ValueError("scan weights must have positive coverage")
    sx = float(x) + float(context["vxs"][index]) * tau + context["dx_offsets"][:, index]
    sy = float(y) + float(context["vys"][index]) * tau + context["dy_offsets"][:, index]
    x0 = np.floor(sx).astype(int)
    y0 = np.floor(sy).astype(int)
    inbounds = (x0 >= 0) & (y0 >= 0) & (x0 + 1 < nx) & (y0 + 1 < ny)
    positive = np.zeros(len(tau), dtype=bool)
    for i in np.flatnonzero(inbounds):
        fx = float(sx[i] - x0[i])
        fy = float(sy[i] - y0[i])
        frame = inverse_variance[i]
        iv_frame = (
            (1.0 - fx) * (1.0 - fy) * frame[y0[i], x0[i]]
            + fx * (1.0 - fy) * frame[y0[i], x0[i] + 1]
            + (1.0 - fx) * fy * frame[y0[i] + 1, x0[i]]
            + fx * fy * frame[y0[i] + 1, x0[i] + 1]
        )
        positive[i] = iv_frame > 0.0
    return float(np.sum(weights[positive]) / total_weight)


def random_injection_trials(context, inverse_variance, shape, count, seed, margin, min_coverage=0.9):
    count = int(count)
    if count < 1:
        return [], []
    rng = np.random.default_rng(int(seed))
    ny, nx = shape
    lo_x = float(margin + 4)
    hi_x = float(nx - margin - 5)
    lo_y = float(margin + 4)
    hi_y = float(ny - margin - 5)
    if hi_x <= lo_x or hi_y <= lo_y:
        raise ValueError("cutout is too small for random injection positions")
    positions = []
    velocities = []
    max_attempts = max(1000, 200 * count)
    for _ in range(max_attempts):
        if len(positions) >= count:
            break
        index = int(rng.integers(0, len(context["vxs"])))
        x = float(rng.uniform(lo_x, hi_x))
        y = float(rng.uniform(lo_y, hi_y))
        if track_coverage_fraction(context, inverse_variance, shape, x, y, index) < float(min_coverage):
            continue
        positions.append((x, y))
        velocities.append((float(context["vxs"][index]), float(context["vys"][index])))
    if len(positions) < count:
        raise ValueError(
            f"could not generate {count} random injections with coverage >= {min_coverage}; "
            "reduce the count or scan speed range instead of counting unobservable tracks"
        )
    return positions, velocities



def injection_pairs(positions, velocities, paired=False):
    if paired:
        return list(zip(positions, velocities))
    return [(position, velocity) for position in positions for velocity in velocities]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("fits", type=Path)
    parser.add_argument("--gaia-cache", type=Path, required=True)
    parser.add_argument("--residual-cache", type=Path, required=True)
    parser.add_argument("--ephemeris-cache", type=Path, default=Path("tess-ephemeris-cache"))
    parser.add_argument("--ephemeris-cache-only", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("curve-injection-metrics.json"))
    parser.add_argument("--scan-metrics", type=Path, default=None)
    parser.add_argument("--margin", type=int, default=None)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--random-injection-count", type=int, default=0)
    parser.add_argument("--random-seed", type=int, default=7)
    parser.add_argument("--injection-position", nargs=2, type=float, action="append", default=None, metavar=("X", "Y"))
    parser.add_argument("--injection-velocity", nargs=2, type=float, action="append", default=None, metavar=("VX", "VY"))
    parser.add_argument("--injection-flux", type=float, action="append", default=None)
    args = parser.parse_args()
    settings = reconstruction_settings(args.scan_metrics)
    margin = int(settings["margin"] if args.margin is None else args.margin)
    ScanArgs.margin = margin
    ScanArgs.cpu = bool(args.cpu)

    started = time.time()
    source, wcs, meta, residuals, coefficients = load_residuals(
        args.fits, args.gaia_cache, args.residual_cache, bin_hours=settings["bin_hours"],
        epsf_solver=settings["epsf_solver"],
    )
    use_bins, rejection_meta = quality_bins(residuals, coefficients, background_sigma=settings["background_outlier_sigma"])
    tm = source.time[use_bins]
    models = reconstruct_static_models(source, coefficients)
    raw_flux = source.flux[use_bins].astype(np.float64)
    static_models = models[use_bins].astype(np.float64)
    frozen_residuals = raw_flux - static_models
    residual_difference = float(np.nanmax(np.abs(frozen_residuals - residuals[use_bins])))

    null_numerator, null_inverse_variance, null_weights, _, _ = prepare_matched_filter_frames(frozen_residuals, tm, filter_sigma=settings["filter_sigma"])
    context = exact_context(
        wcs, raw_flux.shape[1:], tm, null_weights, args.ephemeris_cache,
        cache_only=args.ephemeris_cache_only, velocity_step=settings["velocity_step"], reference_epoch=float(np.median(source.time)),
        min_speed=settings["min_speed"], max_speed=settings["max_speed"],
        parallactic_cone_deg=settings["parallactic_cone_deg"], ephemeris_step_hours=settings["ephemeris_step_hours"],
        oriented_velocity_grid=settings["oriented_velocity_grid"],
    )
    if settings["noise_scale_factor"] is None:
        noise_calibration = estimate_random_path_noise_scale(
            null_numerator, null_inverse_variance, null_weights, context["tau"],
            context["vxs"], context["vys"], context["dx_offsets"], context["dy_offsets"],
            margin=margin, grid_count=settings["noise_grid_count"], use_gpu=not args.cpu,
        )
    else:
        noise_calibration = {
            "noise_scale_factor": settings["noise_scale_factor"],
            "source": "production scan metrics",
            "method": "reuse authoritative scan temporal-covariance calibration",
        }
    noise_scale_factor = float(noise_calibration["noise_scale_factor"])
    null_scan = run_exact_scan(
        null_numerator, null_inverse_variance, null_weights, context["tau"],
        context["vxs"], context["vys"], context["dx_offsets"], context["dy_offsets"], ScanArgs,
    )
    null_summary = summarize_matched_scan(
        null_scan, context["vxs"], context["vys"], context["domain"], noise_scale_factor=noise_scale_factor
    )

    if args.random_injection_count:
        positions, velocities = random_injection_trials(
            context, null_inverse_variance, raw_flux.shape[1:], args.random_injection_count, args.random_seed, margin,
        )
        injection_selection = "scan-domain-random"
    else:
        positions = [tuple(row) for row in (args.injection_position or [(48, 42), (52, 36), (45, 55)])]
        velocities = [tuple(row) for row in (args.injection_velocity or [(-2.64, 0.0), (-2.12, -0.08), (-1.52, 0.12)])]
        injection_selection = "explicit-or-historical-default"
    fluxes = list(args.injection_flux or [0.8, 1.5, 3.0])
    if not positions or not velocities or not fluxes:
        raise ValueError("injection positions, velocities, and fluxes must be non-empty")
    rows = []
    for (x0, y0), (vx, vy) in injection_pairs(positions, velocities, paired=bool(args.random_injection_count)):
        for total_flux in fluxes:
            truth = {"x": x0, "y": y0, "vx": vx, "vy": vy}
            injected_raw, injection_meta = inject_curve_source(raw_flux, context, x0, y0, vx, vy, total_flux)
            injected_residuals = injected_raw - static_models
            summary, numerator, inverse_variance, weights, _ = scan_residuals(injected_residuals, tm, context, noise_scale_factor, filter_sigma=settings["filter_sigma"])
            match, _ = best_injection_match(summary["clustered_candidates"], truth)
            consistency = None
            consistency_verdict = None
            if match is not None:
                consistency = matched_random_path_calibration(
                    match, numerator, inverse_variance, weights, context["tau"],
                    context["vxs"], context["vys"], context["dx_offsets"], context["dy_offsets"],
                    noise_scale_factor=noise_scale_factor, use_gpu=not args.cpu,
                )
                consistency_verdict = paper_consistency_verdict(consistency)
            rows.append({
                "x": x0,
                "y": y0,
                "vx": vx,
                "vy": vy,
                "input_total_e_per_s": total_flux,
                "recovered": match is not None and match["rank"] <= 5,
                "consistency_filtered_recovered": (
                    match is not None and match["rank"] <= int(settings["calibrate_candidates"])
                    and consistency_verdict is not None and consistency_verdict["passed"]
                ),
                "match": match,
                "matched_calibration": consistency,
                "paper_consistency": consistency_verdict,
                "top_candidates": summary["clustered_candidates"][:5],
                **injection_meta,
            })
            print(
                f"curve injection x{x0} y{y0} vx{vx} vy{vy} flux{total_flux}: "
                f"recovered={rows[-1]['recovered']} rank={None if match is None else match['rank']}",
                flush=True,
            )

    grouped = {}
    for flux in fluxes:
        subset = [row for row in rows if row["input_total_e_per_s"] == flux]
        grouped[str(flux)] = {
            "count": len(subset),
            "recovered": int(sum(row["recovered"] for row in subset)),
            "recovery_fraction": float(np.mean([row["recovered"] for row in subset])),
            "consistency_filtered_recovered": int(sum(row["consistency_filtered_recovered"] for row in subset)),
            "consistency_filtered_recovery_fraction": float(np.mean([row["consistency_filtered_recovered"] for row in subset])),
        }
    result = {
        "schema": "tno2-curve-injection-recovery-v2-configurable",
        "scan_reconstruction_settings": settings,
        "injection_selection": injection_selection,
        "random_injection_count": int(args.random_injection_count),
        "random_seed": int(args.random_seed),
        "scan_metrics": None if args.scan_metrics is None else str(args.scan_metrics),
        "mode": "raw-frame curve-aware Gaussian matched-filter injection–recovery with post-selection consistency scoring",
        "coverage_model": "a frame counts toward injection-track coverage only when its null-image bilinearly interpolated inverse variance is positive",
        "path_model": "pixel-integrated Gaussian injections in raw binned flux follow exact inverse-distance-scaled TESS spacecraft parallax paths plus trial-linear motion",
        "limitation": "Static Gaia/ePSF coefficients are frozen at the null-image fit rather than refit for every injection; injected flux is added before static-model subtraction, temporal cleaning, and the exact curved scan.",
        "frozen_static_model_max_residual_difference": residual_difference,
        "noise_calibration": noise_calibration,
        "input_bins": int(len(source.time)),
        "retained_bins": int(len(tm)),
        "velocity_trials": int(len(context["vxs"])),
        "null_top_candidates": null_summary["clustered_candidates"][:5],
        "flux_summary": grouped,
        "injections": rows,
        "elapsed_seconds": float(time.time() - started),
        **rejection_meta,
        **meta,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(blind_search.json_ready(result), separators=(",", ":"), allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(blind_search.json_ready({"flux_summary": grouped, "elapsed_seconds": result["elapsed_seconds"]}), separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
