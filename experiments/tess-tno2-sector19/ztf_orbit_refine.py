"""Refine the frozen TESS-chain extrapolation with ZTF shift-and-stack validation.

The rate correction is fitted only in a discovery group.  Photometry in later
groups then follows that frozen correction, providing cross-group validation
rather than a fit to the full ZTF season.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, shift

from ztf_validate import palomar_night_key, robust_mad


def prepare_cube(cube, clip_sigma=5.0):
    noise = np.array([robust_mad(image[np.isfinite(image)]) for image in cube])
    noise = np.maximum(noise, np.nanmedian(noise) * 0.5)
    clipped = np.array([
        np.clip(image, -clip_sigma * sigma, clip_sigma * sigma)
        for image, sigma in zip(cube, noise)
    ])
    return clipped, 1.0 / noise**2, noise


def weighted_mean_stack(cube, inverse_variance, min_fraction=0.6):
    finite = np.isfinite(cube)
    inverse_variance = np.asarray(inverse_variance, dtype=float)
    if inverse_variance.ndim == 1:
        weight_cube = np.where(finite, inverse_variance[:, None, None], 0.0)
    elif inverse_variance.shape == cube.shape:
        weight_cube = np.where(finite & np.isfinite(inverse_variance), inverse_variance, 0.0)
    else:
        raise ValueError("inverse_variance must be per-exposure or match the cube shape")
    weight_sum = weight_cube.sum(axis=0)
    contributing = finite & (weight_cube > 0.0)
    stacked = np.sum(
        np.where(finite, cube * weight_cube, 0.0), axis=0
    ) / np.maximum(weight_sum, 1e-12)
    insufficient = contributing.sum(axis=0) < max(2, int(min_fraction * len(cube)))
    stacked[insufficient | (weight_sum <= 0.0)] = np.nan
    return stacked


def shifted_stack(cube, inverse_variance, jd, vx, vy):
    reference = float(np.median(jd))
    shifted = np.array([
        shift(
            image,
            (-vy * (epoch - reference), -vx * (epoch - reference)),
            order=1,
            mode="constant",
            cval=np.nan,
            prefilter=False,
        )
        for image, epoch in zip(cube, jd)
    ])
    return weighted_mean_stack(shifted, inverse_variance), reference


def detection_score(stacked, search_radius=60.0):
    weight = gaussian_filter(np.isfinite(stacked).astype(float), 0.8)
    smoothed = gaussian_filter(np.nan_to_num(stacked, nan=0.0), 0.8)
    with np.errstate(invalid="ignore", divide="ignore"):
        normalized = smoothed / weight
    normalized[weight < 0.5] = np.nan
    yy, xx = np.indices(normalized.shape)
    cy = (normalized.shape[0] - 1) / 2.0
    cx = (normalized.shape[1] - 1) / 2.0
    inside = (xx - cx) ** 2 + (yy - cy) ** 2 <= search_radius**2
    values = normalized[inside & np.isfinite(normalized)]
    median = float(np.nanmedian(values))
    sigma = robust_mad(values)
    zmap = (normalized - median) / sigma if sigma else normalized * np.nan
    zmap[~inside] = np.nan
    peak_index = np.unravel_index(np.nanargmax(zmap), zmap.shape)
    return {
        "z": float(zmap[peak_index]),
        "x": float(peak_index[1] - cx),
        "y": float(peak_index[0] - cy),
        "center_z": float(zmap[int(round(cy)), int(round(cx))]),
        "noise_mad": float(sigma),
    }, zmap, normalized


def scan_rate_correction(cube, inverse_variance, jd, scan_range=2.0, coarse_step=0.2):
    rows = []

    def trial(vx, vy):
        stacked, reference = shifted_stack(cube, inverse_variance, jd, vx, vy)
        score, _, _ = detection_score(stacked)
        score.update(vx=float(vx), vy=float(vy), reference_jd=reference)
        rows.append(score)

    coarse = np.arange(-scan_range, scan_range + 1e-9, coarse_step)
    for vx in coarse:
        for vy in coarse:
            trial(vx, vy)
    best = max(rows, key=lambda row: row["z"])
    for vx in np.arange(best["vx"] - 0.15, best["vx"] + 0.151, 0.05):
        for vy in np.arange(best["vy"] - 0.15, best["vy"] + 0.151, 0.05):
            if any(abs(vx - row["vx"]) < 1e-9 and abs(vy - row["vy"]) < 1e-9 for row in rows):
                continue
            trial(vx, vy)
    rows.sort(key=lambda row: row["z"], reverse=True)
    return rows[0], rows


def aperture_photometry(image, x, y, radius=2.5, annulus=(4.0, 7.0)):
    yy, xx = np.indices(image.shape)
    aperture = (xx - x) ** 2 + (yy - y) ** 2 <= radius**2
    ring_r2 = (xx - x) ** 2 + (yy - y) ** 2
    annulus_mask = (ring_r2 >= annulus[0] ** 2) & (ring_r2 <= annulus[1] ** 2)
    aperture &= np.isfinite(image)
    annulus_mask &= np.isfinite(image)
    if np.count_nonzero(aperture) < 10 or np.count_nonzero(annulus_mask) < 20:
        return None
    background = float(np.nanmedian(image[annulus_mask]))
    return {
        "flux": float(np.nansum(image[aperture] - background)),
        "pixels": int(np.count_nonzero(aperture)),
    }


def photometry_series(data, groups, offset_x, offset_y, vx, vy, reference_jd, dx=0.0, dy=0.0):
    rows = []
    for group in groups:
        cube = data[f"group_{group}_cube"]
        obsjd = data[f"group_{group}_obsjd"]
        jd_key = f"group_{group}_jd_tdb"
        jd = data[jd_key] if jd_key in data else obsjd
        for image, epoch, utc_epoch in zip(cube, jd, obsjd):
            noise = robust_mad(image[np.isfinite(image)])
            cy = (image.shape[0] - 1) / 2.0
            cx = (image.shape[1] - 1) / 2.0
            x_offset = offset_x + vx * (epoch - reference_jd) + dx
            y_offset = offset_y + vy * (epoch - reference_jd) + dy
            measured = aperture_photometry(image, cx + x_offset, cy + y_offset)
            if measured is None:
                continue
            rows.append({
                "jd": float(epoch),
                "night": palomar_night_key(utc_epoch),
                "group": str(group),
                "flux": measured["flux"],
                "pixels": measured["pixels"],
                "noise": float(noise),
                "x_offset": float(x_offset),
                "y_offset": float(y_offset),
            })
    return rows


def summarize_flux(rows, correlation=1.8, clip_sigma=5.0):
    flux = np.array([row["flux"] for row in rows])
    sigma = np.array([
        correlation * np.sqrt(max(row["pixels"], 1)) * row["noise"]
        for row in rows
    ])
    clipped = np.clip(flux, -clip_sigma * sigma, clip_sigma * sigma)
    weights = 1.0 / sigma**2
    mean = float(np.sum(clipped * weights) / np.sum(weights))
    error = float(np.sqrt(1.0 / np.sum(weights)))
    return {
        "n": len(rows),
        "weighted_mean_flux": mean,
        "uncertainty": error,
        "snr": mean / error if error else None,
        "median_flux": float(np.median(flux)),
        "positive_gt30": int(np.sum(flux > 30.0)),
        "positive_gt60": int(np.sum(flux > 60.0)),
    }


def calibrate_noise(data, groups, path):
    normalized_residuals = []
    for radius in [40.0, 60.0, 80.0, 100.0]:
        for degrees in range(0, 360, 45):
            dx = radius * np.cos(np.deg2rad(degrees))
            dy = radius * np.sin(np.deg2rad(degrees))
            rows = photometry_series(data, groups, dx=dx, dy=dy, **path)
            if len(rows) < 3:
                continue
            flux = np.array([row["flux"] for row in rows])
            sigma = np.array([np.sqrt(row["pixels"]) * row["noise"] for row in rows])
            weights = 1.0 / sigma**2
            mean = np.sum(flux * weights) / np.sum(weights)
            zscores = (flux - mean) / sigma
            normalized_residuals.extend(zscores[np.abs(zscores) < 8.0])
    return max(robust_mad(np.array(normalized_residuals)), 1.0)


def displaced_controls(data, groups, path, correlation):
    rows = []
    for radius in [25.0, 40.0, 60.0, 80.0, 100.0, 140.0]:
        for degrees in range(0, 360, 45):
            dx = radius * np.cos(np.deg2rad(degrees))
            dy = radius * np.sin(np.deg2rad(degrees))
            series = photometry_series(data, groups, dx=dx, dy=dy, **path)
            if len(series) < 3:
                continue
            summary = summarize_flux(series, correlation)
            summary.update(radius=radius, angle_deg=degrees, dx=dx, dy=dy)
            rows.append(summary)
    return rows


def leave_one_night_out(rows, correlation):
    output = []
    nights = sorted({row["night"] for row in rows})
    for night in nights:
        subset = [row for row in rows if row["night"] != night]
        if len(subset) >= 3:
            summary = summarize_flux(subset, correlation)
            output.append({"night": night, "snr": summary["snr"], "weighted_mean_flux": summary["weighted_mean_flux"], "n": summary["n"]})
    return output


def validate_path(data, groups, path):
    correlation = calibrate_noise(data, groups, path)
    target_rows = photometry_series(data, groups, **path)
    target = summarize_flux(target_rows, correlation)
    controls = displaced_controls(data, groups, path, correlation)
    control_values = np.array([row["weighted_mean_flux"] for row in controls])
    order = np.argsort([row["jd"] for row in target_rows])
    split_summaries = {}
    for label, indices in {
        "first_half": order[:len(order) // 2],
        "second_half": order[len(order) // 2:],
    }.items():
        if len(indices) >= 2:
            split_summaries[label] = summarize_flux([target_rows[i] for i in indices], correlation)
    lono = leave_one_night_out(target_rows, correlation)
    flux = target["weighted_mean_flux"]
    result = {
        "groups": [str(group) for group in groups],
        "noise_correlation_factor": float(correlation),
        "target": target,
        "approx_r_mag_zp26": float(26.0 - 2.5 * np.log10(flux)) if flux > 0 else None,
        "displaced_control_summary": {
            "count": len(controls),
            "median_weighted_mean_flux": float(np.median(control_values)),
            "mad_weighted_mean_flux": robust_mad(control_values),
            "max_weighted_mean_flux": float(np.max(control_values)),
            "target_exceeds_count": int(np.sum(flux > control_values)),
        },
        "temporal_splits": split_summaries,
        "leave_one_night_out": {
            "count": len(lono),
            "min_snr": float(min(row["snr"] for row in lono)),
            "median_snr": float(np.median([row["snr"] for row in lono])),
            "min_weighted_mean_flux": float(min(row["weighted_mean_flux"] for row in lono)),
            "worst_nights": sorted(lono, key=lambda row: row["snr"])[:5],
        },
        "target_photometry": target_rows,
        "displaced_controls": controls,
    }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stacks_npz", type=Path)
    parser.add_argument("--discovery-group", default="0")
    parser.add_argument("--validation-groups", nargs="+", default=["1"])
    parser.add_argument("--combined-groups", nargs="+", default=["0", "1"])
    parser.add_argument("--scan-range", type=float, default=2.0)
    parser.add_argument("--out", type=Path, default=Path("ztf-orbit-refine-results"))
    args = parser.parse_args()

    data = np.load(args.stacks_npz)
    if str(args.discovery_group) in {str(group) for group in args.validation_groups}:
        parser.error("--validation-groups must be disjoint from --discovery-group")
    cube, inverse_variance, _ = prepare_cube(data[f"group_{args.discovery_group}_cube"])
    jd = data[f"group_{args.discovery_group}_obsjd"]
    started = time.time()
    best, trials = scan_rate_correction(cube, inverse_variance, jd, scan_range=args.scan_range)
    path = {
        "offset_x": best["x"],
        "offset_y": best["y"],
        "vx": best["vx"],
        "vy": best["vy"],
        "reference_jd": best["reference_jd"],
    }
    validation = validate_path(data, args.validation_groups, path)
    combined = validate_path(data, args.combined_groups, path)
    result = {
        "mode": "ZTF shift-and-stack orbit refinement; validation groups follow the correction frozen in the discovery group",
        "discovery_group": str(args.discovery_group),
        "scan": {
            "trial_count": len(trials),
            "scan_range_pixels_per_day": args.scan_range,
            "best": best,
            "top5": trials[:5],
            "runtime_seconds": time.time() - started,
        },
        "frozen_path_pixels_relative_to_uncorrected_ephemeris": path,
        "validation": validation,
        "combined": combined,
        "limitations": [
            "The discovery-group rate scan maximizes over a two-dimensional rate and spatial grid, so its raw z is not a calibrated false-alarm probability.",
            "Validation-group and combined significance use the frozen discovery-group path; later-season groups are not fitted independently.",
            "ZTF pixel coordinates are used for the differential correction. Conversion back to sky coordinates requires the exposure WCS orientation, which is approximately aligned to east/north for these cutouts.",
        ],
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "ztf-orbit-refine-metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({
        "best": best,
        "validation_snr": validation["target"]["snr"],
        "validation_mag": validation["approx_r_mag_zp26"],
        "validation_controls": validation["displaced_control_summary"],
        "combined_snr": combined["target"]["snr"],
        "combined_mag": combined["approx_r_mag_zp26"],
        "combined_controls": combined["displaced_control_summary"],
        "combined_lono": combined["leave_one_night_out"],
    }, indent=2))


if __name__ == "__main__":
    main()
