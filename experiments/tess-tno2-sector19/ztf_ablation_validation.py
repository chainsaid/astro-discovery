"""Test whether fixed-orbit ZTF validation depends on empirical preprocessing choices."""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from orbit_fit import json_ready
from ztf_orbit_refine import prepare_cube
from ztf_posterior_scan import (
    load_exposures,
    local_noise_maps,
    posterior_states,
    scan_posterior,
    sky_aligned_static_mask,
    strong_residual_mask,
)


def ablation_configurations():
    return [
        {
            "name": "baseline_local_inverse_variance",
            "local_inverse_variance": True,
            "artifact_mask": True,
            "repeated_residual_sigma": 3.0,
            "repeated_residual_count": 2,
        },
        {
            "name": "scalar_inverse_variance",
            "local_inverse_variance": False,
            "artifact_mask": True,
            "repeated_residual_sigma": 3.0,
            "repeated_residual_count": 2,
        },
        {
            "name": "no_artifact_mask",
            "local_inverse_variance": True,
            "artifact_mask": False,
            "repeated_residual_sigma": 3.0,
            "repeated_residual_count": 2,
        },
        {
            "name": "strict_static_artifact_mask",
            "local_inverse_variance": True,
            "artifact_mask": True,
            "repeated_residual_sigma": 2.5,
            "repeated_residual_count": 2,
        },
    ]


def select_season_exposures(cube, rows, seasons):
    selected = {str(season) for season in seasons}
    indices = [index for index, row in enumerate(rows) if str(row.get("group")) in selected]
    if len(indices) < 2:
        raise ValueError("selected seasons contain fewer than two exposures")
    return cube[indices], [rows[index] for index in indices]


def scan_configuration(cube, rows, states, light_time, planetary, group, config):
    if group == "combined":
        indices = list(range(len(rows)))
    else:
        indices = [index for index, row in enumerate(rows) if row["group"] == str(group)]
    if len(indices) < 2:
        raise ValueError(f"group {group} has fewer than two exposures")
    subcube = cube[indices]
    subrows = [rows[index] for index in indices]
    clipped, inverse_variance, noise = prepare_cube(subcube)
    noise_map = local_noise_maps(subcube, noise, size=11)
    if config["artifact_mask"]:
        mask = (
            strong_residual_mask(subcube, noise_map, sigma=4.0)
            | sky_aligned_static_mask(
                subcube, noise_map, subrows,
                repeated_sigma=config["repeated_residual_sigma"],
                min_count=config["repeated_residual_count"],
            )
        )
    else:
        mask = np.zeros(subcube.shape, dtype=bool)
    clipped[mask] = np.nan
    if config["local_inverse_variance"]:
        scan_inverse_variance = np.where(
            np.isfinite(noise_map), 1.0 / np.maximum(noise_map, 1e-12) ** 2, 0.0
        )
    else:
        scan_inverse_variance = inverse_variance
    results, scan_runtime = scan_posterior(
        clipped, scan_inverse_variance, subrows, states,
        light_time=light_time, workers=1, planetary=planetary,
        topocentric=True, subpixel=True,
    )
    row = results[0]
    target_z = row["target"]["z"]
    control_z = row["control_max_z"]
    return {
        "group": str(group),
        "configuration": config["name"],
        "exposure_count": int(len(indices)),
        "target_z": target_z,
        "target_peak_xy": [row["target"]["x"], row["target"]["y"]],
        "target_center_z": row["target"]["center_z"],
        "control_max_z": control_z,
        "control_margin_z": None if target_z is None or control_z is None else float(target_z - control_z),
        "above_control": bool(target_z is not None and control_z is not None and target_z > control_z),
        "artifact_masked_entry_fraction": float(np.count_nonzero(mask) / mask.size),
        "scan_runtime_seconds": float(scan_runtime),
    }


_CONTEXT = None


def _initialize_ablation(cube, rows, states, light_time, planetary):
    global _CONTEXT
    _CONTEXT = (cube, rows, states, light_time, planetary)


def _scan_ablation(job):
    group, config = job
    cube, rows, states, light_time, planetary = _CONTEXT
    return scan_configuration(cube, rows, states, light_time, planetary, group, config)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stacks", type=Path, required=True)
    parser.add_argument("--validation-metrics", type=Path, required=True)
    parser.add_argument("--posterior", type=Path, required=True)
    parser.add_argument("--seasons", nargs="+", default=["2020", "2021", "2022", "2023", "2024"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    started = time.time()
    cube, rows = load_exposures(args.stacks, args.validation_metrics)
    cube, rows = select_season_exposures(cube, rows, args.seasons)
    states, light_time, planetary = posterior_states(args.posterior, 0)
    groups = [str(group) for group in args.seasons] + ["combined"]
    configurations = ablation_configurations()
    jobs = [(group, config) for group in groups for config in configurations]
    if int(args.workers) > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(
            max_workers=int(args.workers),
            initializer=_initialize_ablation,
            initargs=(cube, rows, states, light_time, planetary),
        ) as executor:
            rows_out = list(executor.map(_scan_ablation, jobs))
    else:
        _initialize_ablation(cube, rows, states, light_time, planetary)
        rows_out = [_scan_ablation(job) for job in jobs]
    output = {
        "mode": "fixed least-squares-orbit ZTF preprocessing ablation validation",
        "stacks": str(args.stacks),
        "validation_metrics": str(args.validation_metrics),
        "posterior": str(args.posterior),
        "state": states[0][0],
        "configurations": configurations,
        "results": rows_out,
        "summary": {
            config["name"]: {
                "groups_above_control": int(sum(row["above_control"] for row in rows_out if row["configuration"] == config["name"])),
                "combined_control_margin_z": next(
                    row["control_margin_z"] for row in rows_out
                    if row["configuration"] == config["name"] and row["group"] == "combined"
                ),
            }
            for config in configurations
        },
        "runtime_seconds": float(time.time() - started),
        "limitations": "Ablation scans test sensitivity of the fixed least-squares-orbit statistic to local inverse-variance weighting and artifact-mask choices. They do not scan the full posterior family, do not create independent data, and no-artifact masks are stress diagnostics rather than preferred reductions.",
    }
    args.out.write_text(json.dumps(json_ready(output), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(json_ready(output["summary"]), separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
