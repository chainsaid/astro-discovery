"""Fixed-position cross-filter check for a ZTF candidate excess.

The reference filter supplies the moving-frame peak position. This script then
asks whether the comparison filter has flux at that externally fixed position,
using displaced-track controls without re-optimizing the position in the
comparison data.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from artifact_manifest import sha256_file
from orbit_fit import json_ready
from ztf_orbit_refine import prepare_cube
from ztf_posterior_scan import (
    centered_detection_score,
    control_offsets_pixel,
    load_exposures,
    local_noise_maps,
    moving_frame_stack,
    orbit_pixel_track,
    posterior_states,
    sky_aligned_static_mask,
    strong_residual_mask,
)


def masked_local_inverse_variance(cube, rows, local_noise_size=11):
    clipped, _, noise = prepare_cube(cube)
    noise_for_mask = local_noise_maps(cube, noise, size=local_noise_size) if local_noise_size > 1 else noise
    mask = (
        strong_residual_mask(cube, noise_for_mask, sigma=4.0)
        | sky_aligned_static_mask(cube, noise_for_mask, rows, repeated_sigma=3.0, min_count=2)
    )
    clipped[mask] = np.nan
    inverse_variance = np.where(
        np.isfinite(noise_for_mask), 1.0 / np.maximum(noise_for_mask, 1e-12) ** 2, 0.0
    )
    return clipped, inverse_variance, mask


def aperture_flux_profile(stack, radii=(2, 3, 4, 5, 6, 8), background_inner=10.0, background_outer=14.0):
    """Simple curve-of-growth flux diagnostic in weighted-stack image units."""
    yy, xx = np.indices(stack.shape)
    center_x = (stack.shape[1] - 1) / 2.0
    center_y = (stack.shape[0] - 1) / 2.0
    radius2 = (xx - center_x) ** 2 + (yy - center_y) ** 2
    annulus = (radius2 <= float(background_outer) ** 2) & (radius2 > float(background_inner) ** 2)
    annulus_values = stack[annulus]
    background = (
        float(np.nanmedian(annulus_values))
        if np.count_nonzero(np.isfinite(annulus_values)) else float("nan")
    )
    profile = {}
    finite_counts = {}
    for radius in radii:
        aperture = radius2 <= float(radius) ** 2
        values = stack[aperture]
        finite_count = int(np.count_nonzero(np.isfinite(values)))
        profile[str(int(radius))] = (
            float(np.nansum(values - background))
            if finite_count and np.isfinite(background) else float("nan")
        )
        finite_counts[str(int(radius))] = finite_count
    return {
        "background_median_per_pixel": background,
        "background_annulus_pixels": [float(background_inner), float(background_outer)],
        "flux_by_radius": profile,
        "finite_pixels_by_radius": finite_counts,
    }


def score_fixed_offset(cube, inverse_variance, dx, dy, offset_xy):
    ox, oy = (float(offset_xy[0]), float(offset_xy[1]))
    target_stack = moving_frame_stack(cube, inverse_variance, dx + ox, dy + oy, subpixel=True)
    target = centered_detection_score(target_stack, subpixel_center=True)
    controls = []
    for control in control_offsets_pixel():
        control_stack = moving_frame_stack(
            cube, inverse_variance,
            dx + ox + control["dx"], dy + oy + control["dy"],
            subpixel=True,
        )
        score = centered_detection_score(control_stack, subpixel_center=True)
        aperture = aperture_flux_profile(control_stack)
        score["aperture_flux_radius3"] = aperture["flux_by_radius"]["3"]
        score["aperture_flux_radius5"] = aperture["flux_by_radius"]["5"]
        score.update(control)
        controls.append(score)
    center_values = [row["center_z"] for row in controls if row["center_z"] is not None]
    peak_values = [row["z"] for row in controls if row["z"] is not None]
    flux3_values = [row["aperture_flux_radius3"] for row in controls if np.isfinite(row["aperture_flux_radius3"])]
    flux5_values = [row["aperture_flux_radius5"] for row in controls if np.isfinite(row["aperture_flux_radius5"])]
    return {
        "target_center_z": target["center_z"],
        "target_peak_z": target["z"],
        "target_peak_xy_relative_to_fixed_position": [target["x"], target["y"]],
        "aperture_flux": aperture_flux_profile(target_stack),
        "control_center_max_z": float(np.max(center_values)) if center_values else None,
        "control_peak_max_z": float(np.max(peak_values)) if peak_values else None,
        "control_center_median_z": float(np.median(center_values)) if center_values else None,
        "control_aperture_flux_radius3_max": float(np.max(flux3_values)) if flux3_values else None,
        "control_aperture_flux_radius3_median": float(np.median(flux3_values)) if flux3_values else None,
        "control_aperture_flux_radius3_mad": float(1.4826 * np.median(np.abs(np.asarray(flux3_values) - np.median(flux3_values)))) if flux3_values else None,
        "control_aperture_flux_radius5_max": float(np.max(flux5_values)) if flux5_values else None,
        "control_aperture_flux_radius5_median": float(np.median(flux5_values)) if flux5_values else None,
        "control_aperture_flux_radius5_mad": float(1.4826 * np.median(np.abs(np.asarray(flux5_values) - np.median(flux5_values)))) if flux5_values else None,
        "controls": controls,
    }


def posterior_sample_count_from_scan(scan):
    count = scan.get("posterior_sample_count_including_least_squares")
    if count is None:
        return 40
    return max(0, int(count) - 1)


def select_exposures_by_date(cube, rows, end_date=None, omit_date=None):
    indices = list(range(len(rows)))
    if end_date is not None:
        indices = [
            index
            for index in indices
            if str(rows[index]["obsdate"])[:10] <= str(end_date)
        ]
        if not indices:
            raise ValueError(f"no exposures on or before {end_date}")
    if omit_date is not None:
        indices = [
            index
            for index in indices
            if str(rows[index]["obsdate"])[:10] != str(omit_date)
        ]
        if not indices:
            raise ValueError(f"no exposures remain after omitting {omit_date}")
    return cube[indices], [rows[index] for index in indices]


def evaluate_cube(stacks, validation_metrics, group, state, offset_xy, light_time, planetary, end_date=None, omit_date=None):
    cube, rows = load_exposures(Path(stacks), Path(validation_metrics), groups=[group])
    cube, rows = select_exposures_by_date(cube, rows, end_date=end_date, omit_date=omit_date)
    clipped, inverse_variance, mask = masked_local_inverse_variance(cube, rows)
    dx, dy, sky = orbit_pixel_track(state[2], rows, light_time=light_time, planetary=planetary, topocentric=True)
    result = score_fixed_offset(clipped, inverse_variance, dx, dy, offset_xy)
    result.update({
        "exposure_count": int(len(rows)),
        "obsdates": [row["obsdate"] for row in rows],
        "artifact_masked_entry_fraction": float(np.count_nonzero(mask) / mask.size),
        "mean_abs_track_dx_pixel": float(np.mean(np.abs(dx))),
        "mean_abs_track_dy_pixel": float(np.mean(np.abs(dy))),
    })
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-scan", type=Path, required=True, help="scan metrics whose selected state peak supplies the fixed moving-frame offset")
    parser.add_argument("--reference-stacks", type=Path, required=True)
    parser.add_argument("--reference-validation-metrics", type=Path, required=True)
    parser.add_argument("--comparison-stacks", type=Path, required=True)
    parser.add_argument("--comparison-validation-metrics", type=Path, required=True)
    parser.add_argument("--group", required=True)
    parser.add_argument("--state", default="least_squares")
    parser.add_argument("--posterior", type=Path, default=Path("orbit-state-posterior-joint-imagelevel.json"))
    parser.add_argument("--reference-label", default="reference")
    parser.add_argument("--comparison-label", default="comparison")
    parser.add_argument("--end-date", help="optional inclusive UTC YYYY-MM-DD cutoff applied to both cubes")
    parser.add_argument("--fixed-offset-xy", type=float, nargs=2, metavar=("DX", "DY"), help="optional fixed offset overriding the reference-scan peak")
    parser.add_argument("--out", type=Path, default=Path("ztf-cross-filter-check-metrics.json"))
    args = parser.parse_args()

    scan = json.loads(args.reference_scan.read_text(encoding="utf-8"))
    if args.state == "least_squares":
        reference_state = scan["least_squares"]
    else:
        reference_state = next(row for row in scan["state_results"] if row["state_name"] == args.state)
    if args.fixed_offset_xy is not None:
        offset_xy = [float(args.fixed_offset_xy[0]), float(args.fixed_offset_xy[1])]
    else:
        offset_xy = [float(reference_state["target"]["x"]), float(reference_state["target"]["y"])]
    posterior_samples = posterior_sample_count_from_scan(scan)
    states, light_time, planetary = posterior_states(args.posterior, posterior_samples)
    state = next((row for row in states if row[0] == args.state), None)
    if state is None:
        raise ValueError(f"state {args.state} is not present")

    results = {
        args.reference_label: evaluate_cube(
            args.reference_stacks, args.reference_validation_metrics, args.group, state, offset_xy, light_time, planetary,
            end_date=args.end_date,
        ),
        args.comparison_label: evaluate_cube(
            args.comparison_stacks, args.comparison_validation_metrics, args.group, state, offset_xy, light_time, planetary,
            end_date=args.end_date,
        ),
    }
    reference = results[args.reference_label]
    comparison = results[args.comparison_label]
    shared_dates = sorted(
        {str(row)[:10] for row in reference["obsdates"]}
        & {str(row)[:10] for row in comparison["obsdates"]}
    )
    leave_one_shared_date_out = []
    for omit_date in shared_dates:
        if (
            not any(str(row)[:10] != omit_date for row in reference["obsdates"])
            or not any(str(row)[:10] != omit_date for row in comparison["obsdates"])
        ):
            continue
        omitted_reference = evaluate_cube(
            args.reference_stacks, args.reference_validation_metrics, args.group, state, offset_xy, light_time, planetary,
            end_date=args.end_date, omit_date=omit_date,
        )
        omitted_comparison = evaluate_cube(
            args.comparison_stacks, args.comparison_validation_metrics, args.group, state, offset_xy, light_time, planetary,
            end_date=args.end_date, omit_date=omit_date,
        )
        margin = (
            omitted_comparison["target_center_z"] - omitted_comparison["control_center_max_z"]
            if omitted_comparison["target_center_z"] is not None and omitted_comparison["control_center_max_z"] is not None else None
        )
        leave_one_shared_date_out.append({
            "omitted_date": omit_date,
            "reference_exposure_count": omitted_reference["exposure_count"],
            "comparison_exposure_count": omitted_comparison["exposure_count"],
            "reference_center_z": omitted_reference["target_center_z"],
            "comparison_center_z": omitted_comparison["target_center_z"],
            "comparison_control_center_max_z": omitted_comparison["control_center_max_z"],
            "comparison_center_margin_z": margin,
            "comparison_passes_center_control": bool(margin is not None and margin > 0.0),
        })
    output = {
        "schema": "tno2-ztf-cross-filter-validation-v2-lineage",
        "mode": "fixed-position cross-filter ZTF validation; comparison filter is not allowed to re-optimize the candidate position",
        "group": str(args.group),
        "state": args.state,
        "end_date": args.end_date,
        "fixed_offset_xy_from_reference_scan": offset_xy,
        "fixed_offset_source": "command-line" if args.fixed_offset_xy is not None else "reference_scan_peak",
        "reference_scan": str(args.reference_scan),
        "time_scales": {"obsjd": "UTC", "ephemeris_jd": "TDB"},
        "input_manifest": {
            "posterior_sha256": sha256_file(args.posterior),
            "reference_stacks": str(args.reference_stacks),
            "reference_stacks_sha256": sha256_file(args.reference_stacks),
            "reference_validation_metrics": str(args.reference_validation_metrics),
            "reference_validation_metrics_sha256": sha256_file(args.reference_validation_metrics),
            "comparison_stacks": str(args.comparison_stacks),
            "comparison_stacks_sha256": sha256_file(args.comparison_stacks),
            "comparison_validation_metrics": str(args.comparison_validation_metrics),
            "comparison_validation_metrics_sha256": sha256_file(args.comparison_validation_metrics),
        },
        "posterior_samples_loaded": int(posterior_samples),
        "results": results,
        "reference_center_margin_z": (
            reference["target_center_z"] - reference["control_center_max_z"]
            if reference["target_center_z"] is not None and reference["control_center_max_z"] is not None else None
        ),
        "comparison_center_margin_z": (
            comparison["target_center_z"] - comparison["control_center_max_z"]
            if comparison["target_center_z"] is not None and comparison["control_center_max_z"] is not None else None
        ),
        "leave_one_shared_date_out": leave_one_shared_date_out,
        "comparison_confirms_fixed_position": bool(
            comparison["target_center_z"] is not None
            and comparison["control_center_max_z"] is not None
            and comparison["target_center_z"] > comparison["control_center_max_z"]
        ),
        "limitations": [
            "The fixed offset is externally supplied by the reference-filter scan, so this tests positional consistency rather than independent discovery.",
            "Displaced-track controls are empirical and reuse the same finite noise realizations; they are not a calibrated global false-alarm probability.",
            "A non-detection must be interpreted together with filter-specific injection sensitivity and source color; conversely, a positive fixed-position consistency test is supporting evidence rather than an independent detection.",
            "Aperture fluxes are linear weighted-stack diagnostics in zero-point-normalized image units; noise bias, spatially variable artifacts, and orbit smearing mean they are not precision photometry.",
        ],
    }
    args.out.write_text(json.dumps(json_ready(output), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(json_ready({
        "offset_xy": offset_xy,
        "reference_center_z": reference["target_center_z"],
        "comparison_center_z": comparison["target_center_z"],
        "comparison_control_center_max_z": comparison["control_center_max_z"],
        "comparison_confirms": output["comparison_confirms_fixed_position"],
    }), separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
