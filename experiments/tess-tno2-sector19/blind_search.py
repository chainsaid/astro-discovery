"""Blind linear-motion search of Gaia-subtracted TESS cutouts.

The scan itself has no access to the published TNO-2 track. For the benchmark,
the track is evaluated only after candidate selection as a post-selection check.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from astropy.time import Time
from numba import njit, prange
from scipy.ndimage import gaussian_filter

import pilot
from gaia_pilot import load_residuals, quality_bins


@njit(parallel=True, cache=True)
def scan_velocities(data, weights, tau, vxs, vys, margin):
    """Weighted bilinear shift-and-stack maxima for a grid of linear velocities."""
    nt, ny, nx = data.shape
    nv = len(vxs)
    out = np.empty((nv, 4), dtype=np.float64)
    height = ny - 2 * margin
    width = nx - 2 * margin
    required_weight = 0.9 * np.sum(weights)
    for iv in prange(nv):
        acc = np.zeros((height, width), dtype=np.float64)
        coverage = np.zeros((height, width), dtype=np.float64)
        vx = vxs[iv]
        vy = vys[iv]
        for i in range(nt):
            dx = vx * tau[i]
            dy = vy * tau[i]
            wi = weights[i]
            for oy in range(height):
                y = oy + margin
                sy = y + dy
                y0 = int(np.floor(sy))
                fy = sy - y0
                if y0 < 0 or y0 + 1 >= ny:
                    continue
                for ox in range(width):
                    x = ox + margin
                    sx = x + dx
                    x0 = int(np.floor(sx))
                    fx = sx - x0
                    if x0 < 0 or x0 + 1 >= nx:
                        continue
                    v00 = data[i, y0, x0]
                    v01 = data[i, y0, x0 + 1]
                    v10 = data[i, y0 + 1, x0]
                    v11 = data[i, y0 + 1, x0 + 1]
                    val = ((1 - fy) * ((1 - fx) * v00 + fx * v01) +
                           fy * ((1 - fx) * v10 + fx * v11))
                    acc[oy, ox] += wi * val
                    coverage[oy, ox] += wi
        flat_acc = acc.ravel()
        flat_coverage = coverage.ravel()
        means = np.full(height * width, np.nan, dtype=np.float64)
        valid = np.empty(height * width, dtype=np.float64)
        nvalid = 0
        for ip in range(height * width):
            if flat_coverage[ip] >= required_weight:
                mean = flat_acc[ip] / flat_coverage[ip]
                means[ip] = mean
                valid[nvalid] = mean
                nvalid += 1
        zmax = np.nan
        best = 0
        if nvalid:
            observed = valid[:nvalid]
            med = np.median(observed)
            mad = 1.4826 * np.median(np.abs(observed - med))
            if mad != 0 and np.isfinite(mad):
                best_z = -np.inf
                for ip in range(height * width):
                    if np.isfinite(means[ip]):
                        z = (means[ip] - med) / mad
                        if z > best_z:
                            best_z = z
                            best = ip
                zmax = best_z
        out[iv, 0] = zmax
        out[iv, 1] = best % width + margin
        out[iv, 2] = best // width + margin
        out[iv, 3] = means[best] if nvalid else np.nan
    return out


def prepare_search_frames(residuals, tm):
    sub, scale, wt = pilot.clean(residuals, tm)
    clipped = np.clip(sub, -8 * scale, 8 * scale) / scale**1.25 * (np.abs(sub) < 20 * scale)
    data = gaussian_filter(clipped, (0, .8, .8))
    return np.ascontiguousarray(data.astype("f4")), np.ascontiguousarray(wt.astype("f8")), scale


def velocity_axis(vmin, vmax, step):
    if step <= 0 or vmax < vmin:
        raise ValueError("velocity grid requires positive step and vmax >= vmin")
    count = int(np.floor((vmax - vmin) / step + 1e-9)) + 1
    values = vmin + step * np.arange(count)
    if np.isclose(values[-1], vmax, rtol=0.0, atol=max(abs(step) * 1e-6, 1e-12)):
        values[-1] = vmax
    return values


def velocity_grid(vx_min, vx_max, vx_step, vy_min, vy_max, vy_step):
    vx = velocity_axis(vx_min, vx_max, vx_step)
    vy = velocity_axis(vy_min, vy_max, vy_step)
    vxs, vys = np.meshgrid(vx, vy)
    return (np.ascontiguousarray(vxs.ravel(), dtype="f8"),
            np.ascontiguousarray(vys.ravel(), dtype="f8"))


def physical_domain(vxs, vys, min_west_speed=1.0, max_speed=3.2, max_vy_ratio=0.1):
    speed = np.hypot(vxs, vys)
    return (vxs <= -min_west_speed) & (speed <= max_speed) & (np.abs(vys) <= max_vy_ratio * np.abs(vxs))


def rows_from_scan(out, vxs, vys):
    return [
        {
            "z": float(out[i, 0]),
            "x": int(out[i, 1]),
            "y": int(out[i, 2]),
            "vx": float(vxs[i]),
            "vy": float(vys[i]),
            "weighted_mean": float(out[i, 3]),
        }
        for i in range(len(out))
    ]


def cluster_candidates(rows, max_candidates=10, position_radius=5.0):
    """Merge repeated velocity samples that land at the same reference position."""
    selected = []
    for row in sorted(rows, key=lambda item: item["z"], reverse=True):
        duplicate = any((row["x"] - kept["x"])**2 + (row["y"] - kept["y"])**2 <= position_radius**2
                        for kept in selected)
        if not duplicate:
            selected.append(dict(row, rank=len(selected) + 1))
            if len(selected) >= max_candidates:
                break
    return selected


def summarize_scan(out, vxs, vys, domain, max_candidates=10):
    rows = rows_from_scan(out, vxs, vys)
    domain_rows = [row for row, keep in zip(rows, domain) if keep]
    ordered = sorted(domain_rows, key=lambda item: item["z"], reverse=True)
    return {
        "trial_count": int(len(rows)),
        "domain_trial_count": int(len(domain_rows)),
        "top": ordered[:20],
        "clustered_candidates": cluster_candidates(domain_rows, max_candidates=max_candidates),
    }


def fitted_truth_track(tm, wcs, reference_epoch):
    """Benchmark-only comparison, evaluated after the blind candidate selection."""
    track = pilot.model(Time(tm + 2457000, format="jd", scale="tdb"), wcs)
    design = np.vstack([tm - reference_epoch, np.ones_like(tm)]).T
    vx, x0 = np.linalg.lstsq(design, track[0], rcond=None)[0]
    vy, y0 = np.linalg.lstsq(design, track[1], rcond=None)[0]
    return {"vx": float(vx), "vy": float(vy), "x": float(x0), "y": float(y0)}


def match_truth(candidates, truth):
    matches = []
    for candidate in candidates:
        position_error = float(np.hypot(candidate["x"] - truth["x"], candidate["y"] - truth["y"]))
        velocity_error = float(np.hypot(candidate["vx"] - truth["vx"], candidate["vy"] - truth["vy"]))
        matches.append(dict(candidate, position_error_px=position_error,
                            velocity_error_px_per_day=velocity_error))
    return matches


def nearest_truth_trial(out, vxs, vys, domain, truth):
    nearest = int(np.argmin((vxs - truth["vx"])**2 + (vys - truth["vy"])**2))
    row = {
        "z": float(out[nearest, 0]),
        "x": int(out[nearest, 1]),
        "y": int(out[nearest, 2]),
        "vx": float(vxs[nearest]),
        "vy": float(vys[nearest]),
        "weighted_mean": float(out[nearest, 3]),
    }
    row["in_domain"] = bool(domain[nearest])
    row["rank_in_domain"] = int(np.count_nonzero((out[:, 0] > out[nearest, 0]) & domain) + 1) if domain[nearest] else None
    row["position_error_px"] = float(np.hypot(row["x"] - truth["x"], row["y"] - truth["y"]))
    row["velocity_error_px_per_day"] = float(np.hypot(row["vx"] - truth["vx"], row["vy"] - truth["vy"]))
    return row


def fixed_trial_split_scores(data, weights, tau, candidate):
    """Fixed-pixel temporal-split score for a post-selected candidate."""
    yy, xx = np.indices(data.shape[1:])
    ann = ((xx - candidate["x"])**2 + (yy - candidate["y"])**2 >= 9**2) & \
          ((xx - candidate["x"])**2 + (yy - candidate["y"])**2 <= 20**2)
    displacement = np.array([candidate["vx"], candidate["vy"]])[:, None] * tau
    scores = []
    for label, use in [("first", tau <= 0), ("second", tau > 0)]:
        stacked = pilot.stack(data[use], weights[use], displacement[:, use])
        sigma = pilot.mad(stacked[ann])
        scores.append({
            "split": label,
            "fixed_pixel_score": float((stacked[candidate["y"], candidate["x"]] - np.nanmedian(stacked[ann])) / sigma),
        })
    return scores


def fixed_trial_scores(data, weights, tau, candidate):
    yy, xx = np.indices(data.shape[1:])
    ann = ((xx - candidate["x"])**2 + (yy - candidate["y"])**2 >= 9**2) & \
          ((xx - candidate["x"])**2 + (yy - candidate["y"])**2 <= 20**2)
    displacement = np.array([candidate["vx"], candidate["vy"]])[:, None] * tau
    stacked = pilot.stack(data, weights, displacement)
    sigma = pilot.mad(stacked[ann])
    return {
        "full_fixed_pixel_score": float((stacked[candidate["y"], candidate["x"]] - np.nanmedian(stacked[ann])) / sigma),
        "splits": fixed_trial_split_scores(data, weights, tau, candidate),
        "segments": segmented_fixed_trial_scores(data, weights, tau, candidate),
    }


def stacked_pixel_measurement(data, weights, tau, candidate, use):
    yy, xx = np.indices(data.shape[1:])
    ann = ((xx - candidate["x"])**2 + (yy - candidate["y"])**2 >= 9**2) & \
          ((xx - candidate["x"])**2 + (yy - candidate["y"])**2 <= 20**2)
    displacement = np.array([candidate["vx"], candidate["vy"]])[:, None] * tau
    stacked = pilot.stack(data[use], weights[use], displacement[:, use])
    local = stacked[ann]
    background = float(np.nanmedian(local))
    sigma = pilot.mad(local)
    flux = float(stacked[candidate["y"], candidate["x"]] - background)
    return {
        "flux": flux,
        "background": background,
        "local_mad": float(sigma),
        "score": float(flux / sigma) if sigma and np.isfinite(sigma) else None,
        "frames": int(np.count_nonzero(use)),
    }


def segment_masks(tau, count=6):
    order = np.argsort(tau)
    return [
        np.isin(np.arange(len(tau)), indices)
        for indices in np.array_split(order, count)
        if len(indices)
    ]


def segmented_fixed_trial_scores(data, weights, tau, candidate, count=6):
    masks = segment_masks(tau, count=count)
    rows = []
    for index, mask in enumerate(masks):
        rows.append(dict(segment=index, **stacked_pixel_measurement(data, weights, tau, candidate, mask)))
    measured_indices = [
        index for index, row in enumerate(rows)
        if np.isfinite(row["flux"]) and np.isfinite(row["local_mad"]) and row["local_mad"] > 0.0
    ]
    flux = np.array([rows[index]["flux"] for index in measured_indices])
    sigma = np.array([max(rows[index]["local_mad"], 1e-12) for index in measured_indices])
    if len(measured_indices) >= 2:
        inverse_variance = 1.0 / sigma**2
        mean = float(np.sum(flux * inverse_variance) / np.sum(inverse_variance))
        chi2_dof = float(np.sum(((flux - mean) / sigma)**2) / max(len(measured_indices) - 1, 1))
    else:
        chi2_dof = None
    if measured_indices:
        strongest = int(measured_indices[int(np.argmax(flux))])
        keep = np.ones(len(tau), dtype=bool)
        strongest_times = masks[strongest]
        keep[strongest_times] = False
        without = stacked_pixel_measurement(data, weights, tau, candidate, keep)
    else:
        strongest = None
        without = {"score": None}
    full = stacked_pixel_measurement(data, weights, tau, candidate, np.ones(len(tau), dtype=bool))
    full_score = full["score"] or 0.0
    return {
        "count": int(len(rows)),
        "measured_count": int(len(measured_indices)),
        "flux_chi2_per_dof": chi2_dof,
        "strongest_segment": strongest,
        "without_strongest_score": without["score"],
        "without_strongest_fraction_of_full": float((without["score"] or 0.0) / full_score) if full_score and without["score"] is not None else None,
        "rows": rows,
    }


def reversed_time_frames(data, weights, tau):
    """Reverse time while preserving the correspondence between frames and cadence."""
    return data[::-1].copy(), weights[::-1].copy(), np.ascontiguousarray(-tau[::-1])


def candidate_fixed_trial_scores(data, weights, tau, candidates, max_candidates=3):
    rows = []
    for candidate in candidates[:max_candidates]:
        stationary = dict(candidate, vx=0.0, vy=0.0)
        reversed_data, reversed_weights, reversed_tau = reversed_time_frames(data, weights, tau)
        rows.append({
            "rank": candidate["rank"],
            "x": candidate["x"],
            "y": candidate["y"],
            "vx": candidate["vx"],
            "vy": candidate["vy"],
            "forward_time": fixed_trial_scores(data, weights, tau, candidate),
            "reversed_time": fixed_trial_scores(reversed_data, reversed_weights, reversed_tau, candidate),
            "stationary_velocity": fixed_trial_scores(data, weights, tau, stationary),
        })
    return rows


def json_ready(value):
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    return value


def scan_one(data, weights, tau, vxs, vys, margin, label):
    started = time.time()
    out = scan_velocities(data, weights, tau, vxs, vys, margin)
    print(f"{label}: scanned {len(vxs)} velocities in {time.time() - started:.1f}s", flush=True)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("fits", type=Path)
    parser.add_argument("--gaia-cache", type=Path, default=Path("gaia-dr3-cache.ecsv"))
    parser.add_argument("--residual-cache", type=Path, default=Path("gaia-residual-cache.npz"))
    parser.add_argument("--out", type=Path, default=Path("blind-results"))
    parser.add_argument("--bin-hours", type=float, default=3.0)
    parser.add_argument("--background-outlier-sigma", type=float, default=3.0)
    parser.add_argument("--vx-min", type=float, default=-3.0)
    parser.add_argument("--vx-max", type=float, default=3.0)
    parser.add_argument("--vx-step", type=float, default=0.03)
    parser.add_argument("--vy-min", type=float, default=-0.75)
    parser.add_argument("--vy-max", type=float, default=0.75)
    parser.add_argument("--vy-step", type=float, default=0.03)
    parser.add_argument("--margin", type=int, default=8)
    parser.add_argument("--min-west-speed", type=float, default=1.0)
    parser.add_argument("--max-speed", type=float, default=3.2)
    parser.add_argument("--max-vy-ratio", type=float, default=0.1,
                        help="ecliptic-like path prior; pure ecliptic-longitude motion has |Dec/RA| rate ratio about 0.061 for this field")
    parser.add_argument("--no-time-controls", action="store_true")
    parser.add_argument("--seed", type=int, default=4)
    args = parser.parse_args()

    args.out.mkdir(exist_ok=True, parents=True)
    source, wcs, meta, residuals, coefficients = load_residuals(
        args.fits, args.gaia_cache, args.residual_cache, bin_hours=args.bin_hours
    )
    use_bins, rejection_meta = quality_bins(
        residuals, coefficients, background_sigma=args.background_outlier_sigma
    )
    tm = source.time[use_bins]
    data, weights, _ = prepare_search_frames(residuals[use_bins], tm)
    reference_epoch = float(np.median(source.time))
    tau = tm - reference_epoch
    vxs, vys = velocity_grid(args.vx_min, args.vx_max, args.vx_step,
                             args.vy_min, args.vy_max, args.vy_step)
    domain = physical_domain(vxs, vys, args.min_west_speed, args.max_speed, args.max_vy_ratio)

    forward = scan_one(data, weights, tau, vxs, vys, args.margin, "forward-time")
    result = {
        "mode": "blind linear-motion scan; benchmark truth compared only after selection",
        "search_domain": {
            "vx_min": args.vx_min, "vx_max": args.vx_max, "vx_step": args.vx_step,
            "vy_min": args.vy_min, "vy_max": args.vy_max, "vy_step": args.vy_step,
            "physical_selection": f"vx <= {-args.min_west_speed}, hypot(vx, vy) <= {args.max_speed}, |vy| <= {args.max_vy_ratio}|vx|",
        },
        "input_bins": int(len(source.time)),
        "retained_bins": int(len(tm)),
        "reference_epoch_btjd": reference_epoch,
        **rejection_meta,
        **meta,
    }
    result["forward_time"] = summarize_scan(forward, vxs, vys, domain)

    domain_index = np.flatnonzero(domain)
    domain_vxs = np.ascontiguousarray(vxs[domain_index])
    domain_vys = np.ascontiguousarray(vys[domain_index])
    controls = {}
    if not args.no_time_controls:
        reversed_data, reversed_weights, reversed_tau = reversed_time_frames(data, weights, tau)
        reversed_out = scan_one(reversed_data, reversed_weights, reversed_tau, domain_vxs, domain_vys,
                                args.margin, "reversed-time control")
        rng = np.random.default_rng(args.seed)
        scrambled_tau = np.ascontiguousarray(tau[rng.permutation(len(tau))])
        permuted_out = scan_one(data, weights, scrambled_tau,
                                domain_vxs, domain_vys, args.margin, "scrambled-time control")
        full_domain = np.ones(len(domain_vxs), dtype=bool)
        controls = {
            "reversed_time": summarize_scan(reversed_out, domain_vxs, domain_vys, full_domain),
            "permuted_time": summarize_scan(permuted_out, domain_vxs, domain_vys, full_domain),
            "note": "Time controls destroy the correspondence between frames and linearly increasing displacement while retaining frame noise/systematic content; they are diagnostics, not calibrated false-alarm probabilities.",
        }
        result["time_controls"] = controls

    truth = fitted_truth_track(tm, wcs, reference_epoch)
    result["post_selection_benchmark_truth"] = truth
    result["post_selection_candidate_matches"] = match_truth(
        result["forward_time"]["clustered_candidates"], truth
    )
    result["post_selection_nearest_truth_trial"] = nearest_truth_trial(forward, vxs, vys, domain, truth)
    result["post_selection_candidate_fixed_trial_scores"] = candidate_fixed_trial_scores(
        data, weights, tau, result["forward_time"]["clustered_candidates"]
    )
    nearest = result["post_selection_nearest_truth_trial"]
    stationary = dict(nearest, vx=0.0, vy=0.0)
    reversed_data, reversed_weights, reversed_tau = reversed_time_frames(data, weights, tau)
    result["post_selection_nearest_truth_fixed_trial_scores"] = {
        "forward_time": fixed_trial_scores(data, weights, tau, nearest),
        "reversed_time": fixed_trial_scores(reversed_data, reversed_weights, reversed_tau, nearest),
        "stationary_velocity": fixed_trial_scores(data, weights, tau, stationary),
    }

    (args.out / "blind-metrics.json").write_text(json.dumps(json_ready(result), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    np.savez_compressed(args.out / "blind-scan-rows.npz", forward=forward, vxs=vxs, vys=vys, domain=domain)
    print(json.dumps(json_ready({
        "top_domain_candidate": result["forward_time"]["top"][0],
        "benchmark_truth": truth,
        "top_match": result["post_selection_candidate_matches"][0],
        "nearest_truth_trial": result["post_selection_nearest_truth_trial"],
    }), indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
