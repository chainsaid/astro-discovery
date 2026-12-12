"""Disjoint-subset ZTF posterior-scan validation.

Splitting the same frozen exposure list before scanning tests whether a signal
persists in independent halves rather than arising from one night or artifact.
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from artifact_manifest import sha256_file
from orbit_fit import json_ready
from ztf_validate import palomar_night_key
from ztf_orbit_refine import prepare_cube
from ztf_posterior_scan import (
    load_exposures,
    local_noise_maps,
    posterior_states,
    scan_posterior,
    sky_aligned_static_mask,
    strong_residual_mask,
)


def subset_indices(count, name, jds=None):
    indices = list(range(int(count)))
    if jds is None:
        units = indices
        unit_for_index = {index: index for index in indices}
    else:
        if len(jds) != len(indices):
            raise ValueError("jds must match the exposure count")
        unit_for_index = {index: palomar_night_key(jds[index]) for index in indices}
        units = sorted(set(unit_for_index.values()))
    if name == "first-half":
        selected = set(units[: len(units) // 2])
    elif name == "second-half":
        selected = set(units[len(units) // 2 :])
    elif name == "odd-nights":
        selected = set(units[::2])
    elif name == "even-nights":
        selected = set(units[1::2])
    else:
        raise ValueError(f"unknown subset {name}")
    return [index for index in indices if unit_for_index[index] in selected]


def scan_subset(cube, rows, states, light_time, planetary, indices, workers=1, local_inverse_variance=False):
    subcube = cube[indices]
    subrows = [rows[index] for index in indices]
    clipped, inverse_variance, noise = prepare_cube(subcube)
    noise_map = local_noise_maps(subcube, noise, size=11)
    mask = (
        strong_residual_mask(subcube, noise_map, sigma=4.0)
        | sky_aligned_static_mask(subcube, noise_map, subrows, repeated_sigma=3.0, min_count=2)
    )
    clipped[mask] = np.nan
    if local_inverse_variance:
        scan_inverse_variance = np.where(
            np.isfinite(noise_map), 1.0 / np.maximum(noise_map, 1e-12) ** 2, 0.0
        )
    else:
        scan_inverse_variance = inverse_variance
    results, runtime = scan_posterior(
        clipped, scan_inverse_variance, subrows, states,
        light_time=light_time, workers=int(workers), planetary=planetary,
        topocentric=True, subpixel=True,
    )
    best = results[0]
    fixed_least_squares = next((row for row in results if row["state_name"] == "least_squares"), None)
    finite_controls = [row["control_max_z"] for row in results if row["control_max_z"] is not None]
    output = {
        "exposure_count": int(len(indices)),
        "indices": [int(x) for x in indices],
        "best_state": best["state_name"],
        "target_z": best["target"]["z"],
        "target_peak_xy": [best["target"]["x"], best["target"]["y"]],
        "target_center_z": best["target"]["center_z"],
        "best_control_max_z": best["control_max_z"],
        "scan_control_max_z": float(np.max(finite_controls)) if finite_controls else None,
        "artifact_masked_entry_fraction": float(np.count_nonzero(mask) / mask.size),
        "runtime_seconds": float(runtime),
    }
    if fixed_least_squares is not None:
        output["least_squares"] = {
            "target_z": fixed_least_squares["target"]["z"],
            "target_peak_xy": [fixed_least_squares["target"]["x"], fixed_least_squares["target"]["y"]],
            "target_center_z": fixed_least_squares["target"]["center_z"],
            "control_max_z": fixed_least_squares["control_max_z"],
        }
    return output


def leave_one_night_index_sets(rows):
    nights = sorted({palomar_night_key(row.get("obsjd", row["jd"])) for row in rows})
    index_sets = {}
    for night in nights:
        retained = [
            index for index, row in enumerate(rows)
            if palomar_night_key(row.get("obsjd", row["jd"])) != night
        ]
        if retained:
            index_sets[night] = retained
    return index_sets


_LOO_CONTEXT = None


def _initialize_leave_one_night(cube, rows, state, light_time, planetary, local_inverse_variance):
    global _LOO_CONTEXT
    _LOO_CONTEXT = (cube, rows, state, light_time, planetary, local_inverse_variance)


def _scan_leave_one_night(job):
    night, indices = job
    cube, rows, state, light_time, planetary, local_inverse_variance = _LOO_CONTEXT
    result = scan_subset(
        cube, rows, [state], light_time, planetary, indices,
        workers=1, local_inverse_variance=local_inverse_variance,
    )
    retained = set(indices)
    result["omitted_indices"] = [index for index in range(len(rows)) if index not in retained]
    result["omitted_exposure_count"] = int(len(rows) - len(indices))
    return night, result


def leave_one_night_out_scan(cube, rows, state, light_time, planetary, workers=1, local_inverse_variance=False):
    jobs = sorted(leave_one_night_index_sets(rows).items())
    if int(workers) > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(
            max_workers=int(workers),
            initializer=_initialize_leave_one_night,
            initargs=(cube, rows, state, light_time, planetary, local_inverse_variance),
        ) as executor:
            results = list(executor.map(_scan_leave_one_night, jobs))
    else:
        _initialize_leave_one_night(cube, rows, state, light_time, planetary, local_inverse_variance)
        results = [_scan_leave_one_night(job) for job in jobs]
    scans = {str(night): result for night, result in results}
    margins = [
        result["target_z"] - result["scan_control_max_z"]
        for result in scans.values()
        if result["target_z"] is not None and result["scan_control_max_z"] is not None
    ]
    target_zs = [result["target_z"] for result in scans.values() if result["target_z"] is not None]
    return {
        "state": state[0],
        "nights_total": int(len({palomar_night_key(row.get("obsjd", row["jd"])) for row in rows})),
        "nights_tested": int(len(scans)),
        "scans": scans,
        "min_target_z": float(min(target_zs)) if target_zs else None,
        "min_control_margin_z": float(min(margins)) if margins else None,
        "all_above_control": bool(margins) and len(margins) == len(scans) and all(margin > 0.0 for margin in margins),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stacks", type=Path, required=True)
    parser.add_argument("--validation-metrics", type=Path, required=True)
    parser.add_argument("--posterior", type=Path, default=Path("orbit-state-posterior-joint-imagelevel.json"))
    parser.add_argument("--groups", nargs="+", required=True)
    parser.add_argument("--samples", type=int, default=40)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--local-inverse-variance", action="store_true", help="weight pixels by spatially varying local noise maps")
    parser.add_argument("--subsets", nargs="+", default=["first-half", "second-half", "odd-nights", "even-nights"])
    parser.add_argument("--leave-one-night-out", action="store_true", help="scan the invariant least-squares orbit after omitting each whole observing night")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    started = time.time()
    cube, rows = load_exposures(args.stacks, args.validation_metrics, groups=args.groups)
    states, light_time, planetary = posterior_states(args.posterior, args.samples)
    output = {
        "schema": "tno2-ztf-subset-validation-v2-input-timescale",
        "mode": "night-disjoint subset posterior-orbit ZTF validation; exposure ordering is chronological",
        "time_scales": {"obsjd": "UTC", "ephemeris_jd": "TDB"},
        "input_manifest": {
            "posterior_sha256": sha256_file(args.posterior),
            "stacks_sha256": sha256_file(args.stacks),
            "validation_metrics_sha256": sha256_file(args.validation_metrics),
        },
        "stacks": str(args.stacks),
        "validation_metrics": str(args.validation_metrics),
        "posterior": str(args.posterior),
        "groups": [str(x) for x in args.groups],
        "exposure_count": int(len(rows)),
        "posterior_sample_count_including_least_squares": int(len(states)),
        "runtime_seconds": float(time.time() - started),
        "weight_model": "spatially varying local inverse variance" if args.local_inverse_variance else "scalar inverse variance per exposure",
    }
    if args.leave_one_night_out:
        leave_one = leave_one_night_out_scan(
            cube, rows, states[0], light_time, planetary,
            workers=args.workers, local_inverse_variance=args.local_inverse_variance,
        )
        output["mode"] = "leave-one-night-out fixed least-squares-orbit ZTF validation"
        output["leave_one_night_out"] = leave_one
        output["limitations"] = "Leave-one-night-out scans test fixed-orbit persistence against night-specific artifacts; they reuse the same quality-selected exposures and posterior orbit, and their controls are for the least-squares track rather than the full posterior-scan family."
        summary = {
            "leave_one_night_out": {
                "nights": leave_one["nights_tested"],
                "min_target_z": leave_one["min_target_z"],
                "min_control_margin_z": leave_one["min_control_margin_z"],
                "all_above_control": leave_one["all_above_control"],
            }
        }
    else:
        subsets = {}
        for name in args.subsets:
            indices = subset_indices(len(rows), name, jds=[row.get("obsjd", row["jd"]) for row in rows])
            if len(indices) < 2:
                continue
            subsets[name] = scan_subset(cube, rows, states, light_time, planetary, indices, workers=args.workers, local_inverse_variance=args.local_inverse_variance)
            print(json.dumps(json_ready({name: subsets[name]}), separators=(",", ":"), allow_nan=False), flush=True)
        output["subsets"] = subsets
        output["limitations"] = "Subset scans reuse the same posterior orbit and quality-selected exposures as the full scan; they test internal persistence but are not independent discoveries by themselves."
        summary = {
            "subsets": {
                key: {"z": row["target_z"], "control_max_z": row["scan_control_max_z"], "exposures": row["exposure_count"]}
                for key, row in subsets.items()
            }
        }
    output["runtime_seconds"] = float(time.time() - started)
    args.out.write_text(json.dumps(json_ready(output), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(json_ready(summary), separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
