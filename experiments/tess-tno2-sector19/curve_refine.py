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


def refine_candidate(data, weights, tau, candidate, max_velocity_shift=0.12, max_position_shift=1.5, max_acceleration=0.012):
    start = np.array([
        float(candidate["x"]), float(candidate["y"]),
        float(candidate["vx"]), float(candidate["vy"]), 0.0, 0.0,
    ])
    bounds = [
        (start[0] - max_position_shift, start[0] + max_position_shift),
        (start[1] - max_position_shift, start[1] + max_position_shift),
        (start[2] - max_velocity_shift, start[2] + max_velocity_shift),
        (start[3] - max_velocity_shift, start[3] + max_velocity_shift),
        (-max_acceleration, max_acceleration),
        (-max_acceleration, max_acceleration),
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
        "segment_means": segments,
        "segment_normalized_variance": normalized_variance,
        "optimizer": {
            "success": bool(optimum.success),
            "message": str(optimum.message),
            "objective": float(optimum.fun),
            "evaluations": int(optimum.nfev),
        },
    }


def sky_position_and_rate(wcs, refined):
    ra, dec = wcs.pixel_to_world_values(refined["x"], refined["y"])
    # Instantaneous rate at the reference epoch is the linear velocity term;
    # the quadratic terms are acceleration, not part of the reference-epoch rate.
    half_step = 0.25
    x_before = refined["x"] - refined["vx"] * half_step + 0.5 * refined["quadratic_x_px_day2"] * half_step**2
    y_before = refined["y"] - refined["vy"] * half_step + 0.5 * refined["quadratic_y_px_day2"] * half_step**2
    x_after = refined["x"] + refined["vx"] * half_step + 0.5 * refined["quadratic_x_px_day2"] * half_step**2
    y_after = refined["y"] + refined["vy"] * half_step + 0.5 * refined["quadratic_y_px_day2"] * half_step**2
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


def refine_from_metrics(fits_path, metrics_path, rank=1, gaia_cache=None, residual_cache=None):
    metrics, wcs, data, weights, tau = load_candidate_metrics(
        fits_path, metrics_path, gaia_cache=gaia_cache, residual_cache=residual_cache
    )
    candidate = next(
        row for row in metrics["forward_time"]["clustered_candidates"]
        if int(row["rank"]) == int(rank)
    )
    refined = refine_candidate(data, weights, tau, candidate)
    refined["sky"] = sky_position_and_rate(wcs, refined)
    refined["input_candidate"] = candidate
    refined["reference_epoch_btjd"] = metrics["reference_epoch_btjd"]
    return refined


def json_ready(value):
    return blind_search.json_ready(value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("fits", type=Path)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("--rank", type=int, default=1)
    parser.add_argument("--gaia-cache", type=Path, default=None)
    parser.add_argument("--residual-cache", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    refined = refine_from_metrics(
        args.fits,
        args.metrics,
        rank=args.rank,
        gaia_cache=args.gaia_cache,
        residual_cache=args.residual_cache,
    )
    output = json.dumps(json_ready(refined), indent=2, allow_nan=False) + "\n"
    if args.out is not None:
        args.out.write_text(output, encoding="utf-8")
    print(output, flush=True)


if __name__ == "__main__":
    main()
