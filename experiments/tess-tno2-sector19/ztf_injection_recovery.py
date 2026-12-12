"""Inject moving point sources into real ZTF cubes and test posterior-scan recovery.

This measures whether the artifact-masked shift-and-stack pipeline could detect
an on-orbit source of known flux. It is a sensitivity diagnostic, not evidence
for or against the object itself.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from orbit_fit import json_ready
from ztf_orbit_refine import prepare_cube
from artifact_manifest import sha256_file
from ztf_posterior_scan import (
    local_noise_maps,
    load_exposures,
    orbit_pixel_track,
    posterior_states,
    scan_posterior,
    sky_aligned_static_mask,
    strong_residual_mask,
)


def inject_gaussian_track(cube, dx, dy, total_flux, sigma=1.0):
    injected = np.array(cube, dtype=float, copy=True)
    yy, xx = np.indices(cube.shape[1:])
    cx = (cube.shape[2] - 1) / 2.0
    cy = (cube.shape[1] - 1) / 2.0
    norm = float(total_flux) / (2.0 * np.pi * float(sigma) ** 2)
    for index, (xoff, yoff) in enumerate(zip(dx, dy)):
        x0 = cx + float(xoff)
        y0 = cy + float(yoff)
        injected[index] += norm * np.exp(-0.5 * ((xx - x0) ** 2 + (yy - y0) ** 2) / float(sigma) ** 2)
    return injected


def peak_within_pixels(target, radius=2.0):
    x = target.get("x")
    y = target.get("y")
    return bool(x is not None and y is not None and max(abs(float(x)), abs(float(y))) <= float(radius))


def mask_track_region(cube, dx, dy, radius=6.0):
    masked = np.array(cube, dtype=float, copy=True)
    yy, xx = np.indices(cube.shape[1:])
    cx = (cube.shape[2] - 1) / 2.0
    cy = (cube.shape[1] - 1) / 2.0
    for index, (xoff, yoff) in enumerate(zip(dx, dy)):
        inside = (xx - (cx + float(xoff))) ** 2 + (yy - (cy + float(yoff))) ** 2 <= float(radius) ** 2
        masked[index][inside] = np.nan
    return masked


def artifact_mask(cube, raw_cube, noise, rows, strong_sigma, repeated_sigma, repeated_count, local_noise_size):
    noise_for_mask = noise
    if local_noise_size > 1:
        noise_for_mask = local_noise_maps(raw_cube, noise, size=local_noise_size)
    mask = (
        strong_residual_mask(raw_cube, noise_for_mask, sigma=strong_sigma)
        | sky_aligned_static_mask(
            raw_cube, noise_for_mask, rows,
            repeated_sigma=repeated_sigma,
            min_count=repeated_count,
        )
    )
    return mask, noise_for_mask


def select_exposures_before_date(cube, rows, end_date):
    if end_date is None:
        return cube, rows
    indices = [
        index
        for index, row in enumerate(rows)
        if str(row["obsdate"])[:10] <= str(end_date)
    ]
    if not indices:
        raise ValueError(f"no exposures on or before {end_date}")
    return cube[indices], [rows[index] for index in indices]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stacks", type=Path, default=Path("ztf-validation-14d-all/ztf-stacks.npz"))
    parser.add_argument("--validation-metrics", type=Path, default=Path("ztf-validation-14d-all/ztf-validation-metrics.json"))
    parser.add_argument("--posterior", type=Path, default=Path("orbit-state-posterior-joint-imagelevel.json"))
    parser.add_argument("--groups", nargs="*", default=None)
    parser.add_argument("--end-date", help="optional inclusive UTC YYYY-MM-DD cutoff applied after group selection")
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--flux-scales", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    parser.add_argument("--reference-flux", type=float, default=85.0)
    parser.add_argument("--psf-sigma-pixel", type=float, default=1.0)
    parser.add_argument("--strong-residual-sigma", type=float, default=4.0)
    parser.add_argument("--repeated-residual-sigma", type=float, default=3.0)
    parser.add_argument("--repeated-residual-count", type=int, default=2)
    parser.add_argument("--local-noise-size", type=int, default=1)
    parser.add_argument("--local-inverse-variance", action="store_true", help="weight pixels by spatially varying local noise maps")
    parser.add_argument("--injection-offset-pixels", type=float, nargs=2, default=[35.0, -25.0], metavar=("DX", "DY"), help="constant pixel offset for the injected and scanned track, keeping injected flux away from the candidate")
    parser.add_argument("--candidate-mask-radius", type=float, default=6.0, help="pixels around the physical candidate track blanked before injection")
    parser.add_argument("--out", type=Path, default=Path("ztf-injection-recovery-metrics.json"))
    args = parser.parse_args()

    started = time.time()
    raw_cube, rows = load_exposures(args.stacks, args.validation_metrics, groups=args.groups)
    raw_cube, rows = select_exposures_before_date(raw_cube, rows, args.end_date)
    states, light_time, planetary = posterior_states(args.posterior, args.samples)
    injection_state = states[0]
    dx, dy, _ = orbit_pixel_track(injection_state[2], rows, light_time=light_time, planetary=planetary, topocentric=True)
    injection_offset = np.asarray(args.injection_offset_pixels, dtype=float)
    blanked_raw = mask_track_region(raw_cube, dx, dy, radius=args.candidate_mask_radius)
    results = []
    for scale in args.flux_scales:
        total_flux = float(scale) * float(args.reference_flux)
        injected_raw = inject_gaussian_track(
            blanked_raw, dx + injection_offset[0], dy + injection_offset[1], total_flux, sigma=args.psf_sigma_pixel
        )
        clipped, inverse_variance, noise = prepare_cube(injected_raw)
        mask, noise_for_mask = artifact_mask(
            clipped, injected_raw, noise, rows,
            args.strong_residual_sigma, args.repeated_residual_sigma,
            args.repeated_residual_count, args.local_noise_size,
        )
        masked = np.array(clipped, dtype=float, copy=True)
        masked[mask] = np.nan
        if args.local_inverse_variance:
            if getattr(noise_for_mask, "ndim", 0) != 3:
                noise_for_weights = local_noise_maps(injected_raw, noise, size=max(args.local_noise_size, 2))
            else:
                noise_for_weights = noise_for_mask
            scan_inverse_variance = np.where(
                np.isfinite(noise_for_weights), 1.0 / np.maximum(noise_for_weights, 1e-12) ** 2, 0.0
            )
        else:
            scan_inverse_variance = inverse_variance
        scan_rows, runtime = scan_posterior(
            masked, scan_inverse_variance, rows, states,
            light_time=light_time, workers=args.workers,
            planetary=planetary, topocentric=True, subpixel=True,
            constant_offset_pixels=injection_offset,
        )
        best = scan_rows[0]
        finite_controls = [row["control_max_z"] for row in scan_rows if row["control_max_z"] is not None]
        exact = scan_rows[0] if best["state_name"] == injection_state[0] else next((row for row in scan_rows if row["state_name"] == injection_state[0]), None)
        results.append({
            "flux_scale": float(scale),
            "injected_total_flux": float(total_flux),
            "recovered": bool(
                best["target"]["z"] is not None
                and finite_controls
                and best["target"]["z"] > float(np.max(finite_controls))
                and peak_within_pixels(best["target"], radius=2.0)
            ),
            "best_state": best["state_name"],
            "best_target_z": best["target"]["z"],
            "best_target_peak_xy": [best["target"]["x"], best["target"]["y"]],
            "best_control_max_z": best["control_max_z"],
            "scan_control_max_z": float(np.max(finite_controls)) if finite_controls else None,
            "injected_state_recovered": bool(
                exact is not None
                and exact["target"]["z"] is not None
                and finite_controls
                and exact["target"]["z"] > float(np.max(finite_controls))
                and peak_within_pixels(exact["target"], radius=2.0)
            ),
            "injected_state_target_z": exact["target"]["z"] if exact is not None else None,
            "injected_state_target_peak_xy": [exact["target"]["x"], exact["target"]["y"]] if exact is not None else None,
            "injected_state_control_max_z": exact["control_max_z"] if exact is not None else None,
            "artifact_masked_entry_fraction": float(np.count_nonzero(mask) / mask.size),
            "scan_runtime_seconds": float(runtime),
        })
    output = {
        "schema": "tno2-ztf-injection-recovery-v2-lineage",
        "mode": "ZTF posterior-orbit injection-recovery sensitivity diagnostic",
        "posterior": str(args.posterior),
        "time_scales": {"obsjd": "UTC", "ephemeris_jd": "TDB"},
        "input_manifest": {
            "posterior_sha256": sha256_file(args.posterior),
            "stacks": str(args.stacks),
            "stacks_sha256": sha256_file(args.stacks),
            "validation_metrics": str(args.validation_metrics),
            "validation_metrics_sha256": sha256_file(args.validation_metrics),
        },
        "groups": [str(group) for group in args.groups] if args.groups else "all",
        "end_date": args.end_date,
        "exposure_count": int(len(rows)),
        "injected_state": injection_state[0],
        "psf_sigma_pixel": float(args.psf_sigma_pixel),
        "reference_flux": float(args.reference_flux),
        "strong_residual_sigma": float(args.strong_residual_sigma),
        "local_noise_size": int(args.local_noise_size),
        "weight_model": "spatially varying local inverse variance" if args.local_inverse_variance else "scalar inverse variance per exposure",
        "injection_offset_pixels": [float(injection_offset[0]), float(injection_offset[1])],
        "candidate_mask_radius_pixels": float(args.candidate_mask_radius),
        "results": results,
        "runtime_seconds": float(time.time() - started),
        "limitations": "Injections use a circular Gaussian PSF on a constant-offset copy of the least-squares posterior track after blanking a small region around the physical candidate track. They avoid direct addition to candidate flux and limit control contamination, but sample nearby rather than identical noise/artifact pixels. They measure pipeline sensitivity in real data but are not a full blank-field completeness measurement, do not calibrate exact ZTF magnitudes, and do not prove the physical object is present.",
    }
    args.out.write_text(json.dumps(json_ready(output), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(json_ready({
        "exposures": len(rows),
        "recovered": [row["recovered"] for row in results],
        "target_z": [row["best_target_z"] for row in results],
        "control_max_z": [row["scan_control_max_z"] for row in results],
        "seconds": output["runtime_seconds"],
    }), separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
