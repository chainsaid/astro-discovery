"""Reference-filter empirical track correction with frozen comparison-filter validation.

The reference ZTF filter is allowed to fit a small linear-in-time correction to
the pre-season orbit prediction.  That correction is then frozen before the
comparison filter is scored, so the comparison exposures do not participate in
track-parameter selection.  This is a cross-filter consistency test, not an
independent all-archive discovery scan.
"""
import argparse
import json
import multiprocessing as mp
import time
from itertools import product
from pathlib import Path

import numpy as np

from orbit_fit import json_ready
from ztf_cross_filter_check import aperture_flux_profile, masked_local_inverse_variance
from ztf_injection_recovery import inject_gaussian_track, mask_track_region
from ztf_posterior_scan import (
    centered_detection_score,
    control_offsets_pixel,
    load_exposures,
    moving_frame_stack,
    orbit_pixel_track,
    posterior_states,
)

_SCAN_CONTEXT = {}


def correction_track(dx, dy, time_days, params):
    ox, vx, oy, vy = (float(value) for value in params)
    return (
        dx + ox + vx * time_days,
        dy + oy + vy * time_days,
    )


def _init_scan(cube, inverse_variance, dx, dy, time_days):
    _SCAN_CONTEXT.update({
        "cube": cube,
        "inverse_variance": inverse_variance,
        "dx": dx,
        "dy": dy,
        "time_days": time_days,
    })


def _score_correction(task):
    ox, vx, oy, vy, control_index, control_dx, control_dy = task
    cx, cy = correction_track(
        _SCAN_CONTEXT["dx"] + control_dx,
        _SCAN_CONTEXT["dy"] + control_dy,
        _SCAN_CONTEXT["time_days"],
        (ox, vx, oy, vy),
    )
    score = centered_detection_score(
        moving_frame_stack(
            _SCAN_CONTEXT["cube"], _SCAN_CONTEXT["inverse_variance"], cx, cy, subpixel=True
        ),
        subpixel_center=True,
    )
    return {
        "ox": float(ox),
        "vx": float(vx),
        "oy": float(oy),
        "vy": float(vy),
        "control_index": int(control_index),
        "center_z": score["center_z"],
        "peak_z": score["z"],
        "peak_xy": [score["x"], score["y"]],
    }


def parameter_grid(ox_values, vx_values, oy_values, vy_values):
    return list(product(ox_values, vx_values, oy_values, vy_values))


def scan_correction_family(cube, inverse_variance, dx, dy, time_days, params_grid, workers=1, local_control_count=8, include_controls=True):
    controls = control_offsets_pixel()[:local_control_count] if include_controls else []
    tasks = []
    for ox, vx, oy, vy in params_grid:
        tasks.append((ox, vx, oy, vy, -1, 0.0, 0.0))
        for control_index, control in enumerate(controls):
            tasks.append((ox, vx, oy, vy, control_index, control["dx"], control["dy"]))
    started = time.time()
    if workers > 1 and len(tasks) > 1:
        with mp.get_context("fork").Pool(
            processes=int(workers),
            initializer=_init_scan,
            initargs=(cube, inverse_variance, dx, dy, time_days),
        ) as pool:
            rows = pool.map(_score_correction, tasks, chunksize=max(1, len(tasks) // (int(workers) * 8)))
    else:
        _init_scan(cube, inverse_variance, dx, dy, time_days)
        rows = [_score_correction(task) for task in tasks]
    target_rows = [row for row in rows if row["control_index"] == -1]
    control_rows = [row for row in rows if row["control_index"] != -1]
    best_target = max(
        target_rows,
        key=lambda row: (-np.inf if row["center_z"] is None else row["center_z"]),
    )
    best_controls = {}
    for row in control_rows:
        key = row["control_index"]
        old = best_controls.get(key)
        old_z = old["center_z"] if old is not None else None
        if (
            row["center_z"] is not None
            and (old_z is None or row["center_z"] > old_z)
        ):
            best_controls[key] = row
    finite_control_maxima = [
        row["center_z"] for row in best_controls.values() if row["center_z"] is not None
    ]
    return {
        "best_target": best_target,
        "target_rows": target_rows,
        "control_max_center_z": float(np.max(finite_control_maxima)) if finite_control_maxima else None,
        "control_best_count": len(best_controls),
        "grid_size": len(params_grid),
        "local_control_count": len(controls),
        "runtime_seconds": float(time.time() - started),
    }


def evaluate_fixed_track(cube, inverse_variance, cx, cy):
    target_stack = moving_frame_stack(cube, inverse_variance, cx, cy, subpixel=True)
    target = centered_detection_score(target_stack, subpixel_center=True)
    controls = []
    for control in control_offsets_pixel():
        control_stack = moving_frame_stack(
            cube, inverse_variance, cx + control["dx"], cy + control["dy"], subpixel=True
        )
        score = centered_detection_score(control_stack, subpixel_center=True)
        score.update(control)
        controls.append(score)
    center_values = [row["center_z"] for row in controls if row["center_z"] is not None]
    peak_values = [row["z"] for row in controls if row["z"] is not None]
    return {
        "target_center_z": target["center_z"],
        "target_peak_z": target["z"],
        "target_peak_xy_relative_to_track": [target["x"], target["y"]],
        "aperture_flux": aperture_flux_profile(target_stack),
        "control_center_max_z": float(np.max(center_values)) if center_values else None,
        "control_peak_max_z": float(np.max(peak_values)) if peak_values else None,
        "controls": controls,
    }


def load_group(stacks, validation_metrics, group):
    return load_exposures(Path(stacks), Path(validation_metrics), groups=[str(group)])


def prepare_reference_orbit(stacks, validation_metrics, group, posterior_path):
    raw_cube, rows = load_group(stacks, validation_metrics, group)
    clipped, inverse_variance, mask = masked_local_inverse_variance(raw_cube, rows)
    states, light_time, planetary = posterior_states(posterior_path, 0)
    state = states[0]
    dx, dy, _ = orbit_pixel_track(state[2], rows, light_time=light_time, planetary=planetary, topocentric=True)
    return {
        "raw_cube": raw_cube,
        "rows": rows,
        "clipped": clipped,
        "inverse_variance": inverse_variance,
        "mask": mask,
        "state": state,
        "light_time": light_time,
        "planetary": planetary,
        "dx": dx,
        "dy": dy,
    }


def injection_recovery(bundle, cx, cy, flux_scales, reference_flux, injection_offset_xy):
    blanked = mask_track_region(bundle["raw_cube"], cx, cy, radius=6.0)
    rows_out = []
    for scale in flux_scales:
        injected = inject_gaussian_track(
            blanked,
            cx + float(injection_offset_xy[0]),
            cy + float(injection_offset_xy[1]),
            float(scale) * float(reference_flux),
            sigma=1.0,
        )
        clipped, inverse_variance, _ = masked_local_inverse_variance(injected, bundle["rows"])
        result = evaluate_fixed_track(
            clipped,
            inverse_variance,
            cx + float(injection_offset_xy[0]),
            cy + float(injection_offset_xy[1]),
        )
        margin = (
            result["target_center_z"] - result["control_center_max_z"]
            if result["target_center_z"] is not None and result["control_center_max_z"] is not None else None
        )
        rows_out.append({
            "flux_scale": float(scale),
            "injected_total_flux": float(scale) * float(reference_flux),
            "target_center_z": result["target_center_z"],
            "control_center_max_z": result["control_center_max_z"],
            "center_margin_z": margin,
            "fixed_track_recovered": bool(margin is not None and margin > 0.0),
        })
    return rows_out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-stacks", type=Path, required=True)
    parser.add_argument("--reference-validation-metrics", type=Path, required=True)
    parser.add_argument("--comparison-stacks", type=Path, required=True)
    parser.add_argument("--comparison-validation-metrics", type=Path, required=True)
    parser.add_argument("--group", required=True)
    parser.add_argument("--posterior", type=Path, default=Path("orbit-state-posterior-joint-imagelevel.json"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--ox-values", type=float, nargs="+", default=[3.5, 4.5, 5.5, 6.5, 7.5])
    parser.add_argument("--vx-values", type=float, nargs="+", default=[-0.30, -0.27, -0.24, -0.21, -0.18, -0.15, -0.12, -0.09, -0.06, -0.03, 0.0, 0.03, 0.06, 0.09, 0.12, 0.15, 0.18, 0.21, 0.24, 0.27, 0.30])
    parser.add_argument("--oy-values", type=float, nargs="+", default=[-1.5, -0.5, 0.5, 1.5])
    parser.add_argument("--vy-values", type=float, nargs="+", default=[0.0])
    parser.add_argument("--injection-flux-scales", type=float, nargs="+", default=[0.05, 0.1, 0.25])
    parser.add_argument("--reference-flux", type=float, default=85.0)
    parser.add_argument("--injection-offset-pixels", type=float, nargs=2, default=[0.0, 14.0])
    parser.add_argument("--skip-leave-one-out", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("ztf-empirical-track-crossfilter-metrics.json"))
    args = parser.parse_args()

    started = time.time()
    reference = prepare_reference_orbit(
        args.reference_stacks, args.reference_validation_metrics, args.group, args.posterior
    )
    comparison = prepare_reference_orbit(
        args.comparison_stacks, args.comparison_validation_metrics, args.group, args.posterior
    )
    anchor_jd = float(reference["rows"][0]["jd"])
    reference_time = np.array([float(row["jd"]) for row in reference["rows"]], dtype=float) - anchor_jd
    grid = parameter_grid(args.ox_values, args.vx_values, args.oy_values, args.vy_values)
    fit = scan_correction_family(
        reference["clipped"], reference["inverse_variance"], reference["dx"], reference["dy"],
        reference_time, grid, workers=args.workers, include_controls=True,
    )
    params = [
        fit["best_target"]["ox"], fit["best_target"]["vx"],
        fit["best_target"]["oy"], fit["best_target"]["vy"],
    ]
    reference_cx, reference_cy = correction_track(reference["dx"], reference["dy"], reference_time, params)
    comparison_time = np.array([float(row["jd"]) for row in comparison["rows"]], dtype=float) - anchor_jd
    comparison_cx, comparison_cy = correction_track(comparison["dx"], comparison["dy"], comparison_time, params)
    reference_eval = evaluate_fixed_track(
        reference["clipped"], reference["inverse_variance"], reference_cx, reference_cy
    )
    comparison_eval = evaluate_fixed_track(
        comparison["clipped"], comparison["inverse_variance"], comparison_cx, comparison_cy
    )
    comparison_margin = (
        comparison_eval["target_center_z"] - comparison_eval["control_center_max_z"]
        if comparison_eval["target_center_z"] is not None and comparison_eval["control_center_max_z"] is not None else None
    )

    best_center_z = fit["best_target"]["center_z"]
    neighborhood_rows = []
    if best_center_z is not None:
        nearby = [
            row for row in fit.get("target_rows", [])
            if row["center_z"] is not None and best_center_z - row["center_z"] <= 1.0
        ]
        nearby.sort(key=lambda row: row["center_z"], reverse=True)
        for row in nearby[:30]:
            row_params = [row["ox"], row["vx"], row["oy"], row["vy"]]
            row_cx, row_cy = correction_track(comparison["dx"], comparison["dy"], comparison_time, row_params)
            row_eval = evaluate_fixed_track(
                comparison["clipped"], comparison["inverse_variance"], row_cx, row_cy
            )
            row_margin = (
                row_eval["target_center_z"] - row_eval["control_center_max_z"]
                if row_eval["target_center_z"] is not None and row_eval["control_center_max_z"] is not None else None
            )
            neighborhood_rows.append({
                "fit_center_z": row["center_z"],
                "fit_center_z_drop": best_center_z - row["center_z"],
                "params_xy_slope": row_params,
                "comparison_center_z": row_eval["target_center_z"],
                "comparison_control_center_max_z": row_eval["control_center_max_z"],
                "comparison_center_margin_z": row_margin,
                "comparison_passes_center_control": bool(row_margin is not None and row_margin > 0.0),
            })

    leave_one_out = []
    if not args.skip_leave_one_out:
        dates = sorted({str(row["obsdate"])[:10] for row in reference["rows"]})
        for omit_date in dates:
            indices = [
                index for index, row in enumerate(reference["rows"])
                if str(row["obsdate"])[:10] != omit_date
            ]
            omitted_rows = [reference["rows"][index] for index in indices]
            omitted_time = np.array([float(row["jd"]) for row in omitted_rows], dtype=float) - anchor_jd
            omitted_clipped, omitted_inverse_variance, _ = masked_local_inverse_variance(
                reference["raw_cube"][indices], omitted_rows
            )
            omitted_fit = scan_correction_family(
                omitted_clipped, omitted_inverse_variance,
                reference["dx"][indices], reference["dy"][indices],
                omitted_time, grid, workers=args.workers, include_controls=False,
            )
            omitted_params = [
                omitted_fit["best_target"]["ox"], omitted_fit["best_target"]["vx"],
                omitted_fit["best_target"]["oy"], omitted_fit["best_target"]["vy"],
            ]
            omitted_cx, omitted_cy = correction_track(
                comparison["dx"], comparison["dy"], comparison_time, omitted_params
            )
            omitted_eval = evaluate_fixed_track(
                comparison["clipped"], comparison["inverse_variance"], omitted_cx, omitted_cy
            )
            margin = (
                omitted_eval["target_center_z"] - omitted_eval["control_center_max_z"]
                if omitted_eval["target_center_z"] is not None and omitted_eval["control_center_max_z"] is not None else None
            )
            leave_one_out.append({
                "omitted_reference_date": omit_date,
                "fit_params_xy_slope": omitted_params,
                "reference_fit_center_z": omitted_fit["best_target"]["center_z"],
                "comparison_center_z": omitted_eval["target_center_z"],
                "comparison_control_center_max_z": omitted_eval["control_center_max_z"],
                "comparison_center_margin_z": margin,
                "comparison_passes_center_control": bool(margin is not None and margin > 0.0),
            })

    injections = injection_recovery(
        comparison, comparison_cx, comparison_cy,
        args.injection_flux_scales, args.reference_flux, args.injection_offset_pixels,
    )
    output = {
        "mode": "reference-filter empirical linear orbit-track correction with frozen comparison-filter ZTF validation",
        "group": str(args.group),
        "posterior": str(args.posterior),
        "reference": {
            "stacks": str(args.reference_stacks),
            "exposure_count": len(reference["rows"]),
            "obsdates": [row["obsdate"] for row in reference["rows"]],
        },
        "comparison": {
            "stacks": str(args.comparison_stacks),
            "exposure_count": len(comparison["rows"]),
            "obsdates": [row["obsdate"] for row in comparison["rows"]],
        },
        "time_anchor_jd": anchor_jd,
        "correction_model": "dx += ox + vx*(jd-anchor); dy += oy + vy*(jd-anchor), fitted only on reference-filter pixels",
        "parameter_grid": {
            "ox_values": [float(v) for v in args.ox_values],
            "vx_values": [float(v) for v in args.vx_values],
            "oy_values": [float(v) for v in args.oy_values],
            "vy_values": [float(v) for v in args.vy_values],
        },
        "fit": {key: value for key, value in fit.items() if key != "target_rows"},
        "frozen_correction_xy_slope": params,
        "reference_track_first_last_xy": [
            [float(reference_cx[0]), float(reference_cy[0])],
            [float(reference_cx[-1]), float(reference_cy[-1])],
        ],
        "comparison_track_first_last_xy": [
            [float(comparison_cx[0]), float(comparison_cy[0])],
            [float(comparison_cx[-1]), float(comparison_cy[-1])],
        ],
        "reference_fixed_track": reference_eval,
        "comparison_fixed_track": comparison_eval,
        "comparison_center_margin_z": comparison_margin,
        "comparison_passes_center_control": bool(comparison_margin is not None and comparison_margin > 0.0),
        "reference_fit_neighborhood": {
            "center_z_drop_threshold": 1.0,
            "evaluated_count": len(neighborhood_rows),
            "comparison_pass_count": sum(row["comparison_passes_center_control"] for row in neighborhood_rows),
            "comparison_min_margin_z": min((row["comparison_center_margin_z"] for row in neighborhood_rows), default=None),
            "comparison_median_margin_z": float(np.median([row["comparison_center_margin_z"] for row in neighborhood_rows])) if neighborhood_rows else None,
            "rows": neighborhood_rows,
        },
        "reference_night_leave_one_out": leave_one_out,
        "comparison_fixed_track_injections": {
            "injection_offset_pixels": [float(args.injection_offset_pixels[0]), float(args.injection_offset_pixels[1])],
            "reference_flux": float(args.reference_flux),
            "results": injections,
        },
        "runtime_seconds": float(time.time() - started),
        "limitations": [
            "The empirical correction is fitted using only reference-filter pixels and then frozen before comparison-filter scoring; this reduces orbit-extrapolation dilution but the comparison is still same-survey cross-filter evidence rather than an independent telescope/archive validation.",
            "The reference-filter fit scan is a small empirical correction family, not a physical orbital posterior. The default reduced grid scans a broad x-slope range but fixes vy=0 for parsimony; custom vy grids can be supplied. The fitted track must therefore be validated by night omissions and controls rather than interpreted as a standalone detection.",
            "Displaced-track controls reuse the same noise realizations and are not calibrated global false-alarm probabilities. Center-z is the fixed-track statistic; peak-control maxima are conservative diagnostics because peak positions are not externally fixed.",
            "Injections are displaced parallel copies in nearby real noise, not blank-field completeness, and use detector-count flux units rather than calibrated magnitudes.",
        ],
    }
    args.out.write_text(json.dumps(json_ready(output), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(json_ready({
        "params": params,
        "reference_fit_center_z": fit["best_target"]["center_z"],
        "reference_fit_control_max_center_z": fit["control_max_center_z"],
        "comparison_center_z": comparison_eval["target_center_z"],
        "comparison_control_center_max_z": comparison_eval["control_center_max_z"],
        "loo_pass": sum(row["comparison_passes_center_control"] for row in leave_one_out),
        "loo_count": len(leave_one_out),
        "seconds": output["runtime_seconds"],
    }), separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
