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


def artifact_mask(cube, raw_cube, noise, rows, strong_sigma, repeated_sigma, repeated_count, local_noise_size):
    noise_for_mask = noise
    if local_noise_size > 1:
        noise_for_mask = local_noise_maps(raw_cube, noise, size=local_noise_size)
    return (
        strong_residual_mask(raw_cube, noise_for_mask, sigma=strong_sigma)
        | sky_aligned_static_mask(
            raw_cube, noise_for_mask, rows,
            persistent_sigma=5.0,
            repeated_sigma=repeated_sigma,
            min_count=repeated_count,
        )
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stacks", type=Path, default=Path("ztf-validation-14d-all/ztf-stacks.npz"))
    parser.add_argument("--validation-metrics", type=Path, default=Path("ztf-validation-14d-all/ztf-validation-metrics.json"))
    parser.add_argument("--posterior", type=Path, default=Path("orbit-state-posterior-joint-imagelevel.json"))
    parser.add_argument("--groups", nargs="*", default=None)
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--flux-scales", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    parser.add_argument("--reference-flux", type=float, default=85.0)
    parser.add_argument("--psf-sigma-pixel", type=float, default=1.0)
    parser.add_argument("--strong-residual-sigma", type=float, default=4.0)
    parser.add_argument("--repeated-residual-sigma", type=float, default=3.0)
    parser.add_argument("--repeated-residual-count", type=int, default=2)
    parser.add_argument("--local-noise-size", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("ztf-injection-recovery-metrics.json"))
    args = parser.parse_args()

    started = time.time()
    raw_cube, rows = load_exposures(args.stacks, args.validation_metrics, groups=args.groups)
    states, light_time, planetary = posterior_states(args.posterior, args.samples)
    injection_state = states[0]
    dx, dy, _ = orbit_pixel_track(injection_state[2], rows, light_time=light_time, planetary=planetary, topocentric=True)
    results = []
    for scale in args.flux_scales:
        total_flux = float(scale) * float(args.reference_flux)
        injected_raw = inject_gaussian_track(raw_cube, dx, dy, total_flux, sigma=args.psf_sigma_pixel)
        clipped, inverse_variance, noise = prepare_cube(injected_raw)
        mask = artifact_mask(
            clipped, injected_raw, noise, rows,
            args.strong_residual_sigma, args.repeated_residual_sigma,
            args.repeated_residual_count, args.local_noise_size,
        )
        masked = np.array(clipped, dtype=float, copy=True)
        masked[mask] = np.nan
        scan_rows, runtime = scan_posterior(
            masked, inverse_variance, rows, states,
            light_time=light_time, workers=args.workers,
            planetary=planetary, topocentric=True, subpixel=True,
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
                and max(abs(best["target"]["x"] or 99.0), abs(best["target"]["y"] or 99.0)) <= 2.0
            ),
            "best_state": best["state_name"],
            "best_target_z": best["target"]["z"],
            "best_target_peak_xy": [best["target"]["x"], best["target"]["y"]],
            "best_control_max_z": best["control_max_z"],
            "scan_control_max_z": float(np.max(finite_controls)) if finite_controls else None,
            "injected_state_target_z": exact["target"]["z"] if exact is not None else None,
            "injected_state_control_max_z": exact["control_max_z"] if exact is not None else None,
            "artifact_masked_entry_fraction": float(np.count_nonzero(mask) / mask.size),
            "scan_runtime_seconds": float(runtime),
        })
    output = {
        "mode": "ZTF posterior-orbit injection-recovery sensitivity diagnostic",
        "posterior": str(args.posterior),
        "groups": [str(group) for group in args.groups] if args.groups else "all",
        "exposure_count": int(len(rows)),
        "injected_state": injection_state[0],
        "psf_sigma_pixel": float(args.psf_sigma_pixel),
        "reference_flux": float(args.reference_flux),
        "strong_residual_sigma": float(args.strong_residual_sigma),
        "local_noise_size": int(args.local_noise_size),
        "results": results,
        "runtime_seconds": float(time.time() - started),
        "limitations": "Injections use a circular Gaussian PSF and the least-squares posterior track; they measure pipeline sensitivity on real noise/artifacts but do not calibrate exact ZTF magnitudes or prove the physical object is present.",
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
