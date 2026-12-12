"""Measure how well posterior orbit samples cover the post-designation official ZTF track."""
import argparse
import json
from pathlib import Path

import numpy as np

from artifact_manifest import sha256_file
from orbit_fit import json_ready
from ztf_official_track_audit import official_pixel_track
from ztf_posterior_scan import load_exposures, orbit_pixel_track, posterior_states


def coverage(rows, posterior_path, sample_count):
    official_dx, official_dy, official_sky = official_pixel_track(rows)
    states, light_time, planetary = posterior_states(posterior_path, sample_count)
    rows_out = []
    for name, _, state in states:
        dx, dy, _ = orbit_pixel_track(state, rows, light_time=light_time, planetary=planetary, topocentric=True)
        separation = np.sqrt((dx - official_dx) ** 2 + (dy - official_dy) ** 2)
        rows_out.append({
            "state_name": name,
            "rms_separation_pixel": float(np.sqrt(np.mean(separation**2))),
            "mean_separation_pixel": float(np.mean(separation)),
            "max_separation_pixel": float(np.max(separation)),
        })
    best = min(rows_out, key=lambda row: row["rms_separation_pixel"])
    return {
        "sample_count_including_least_squares": int(len(states)),
        "best_state": best,
        "best_rms_by_state": sorted(rows_out, key=lambda row: row["rms_separation_pixel"])[:10],
        "median_state_rms_separation_pixel": float(np.median([row["rms_separation_pixel"] for row in rows_out])),
        "official_first_xy": [float(official_dx[0]), float(official_dy[0])],
        "official_last_xy": [float(official_dx[-1]), float(official_dy[-1])],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stacks", type=Path, required=True)
    parser.add_argument("--validation-metrics", type=Path, required=True)
    parser.add_argument("--posterior", type=Path, default=Path("orbit-state-posterior-joint-imagelevel.json"))
    parser.add_argument("--group", required=True)
    parser.add_argument("--samples", type=int, default=160)
    parser.add_argument("--out", type=Path, default=Path("ztf-posterior-track-coverage-metrics.json"))
    args = parser.parse_args()
    _, rows = load_exposures(args.stacks, args.validation_metrics, groups=[args.group])
    result = coverage(rows, args.posterior, args.samples)
    output = {
        "schema": "tno2-ztf-posterior-track-coverage-v2-lineage",
        "mode": "post-designation posterior-track coverage diagnostic; not independent validation evidence",
        "group": str(args.group),
        "posterior": str(args.posterior),
        "time_scales": {"obsjd": "UTC", "ephemeris_jd": "TDB"},
        "input_manifest": {
            "posterior_sha256": sha256_file(args.posterior),
            "stacks": str(args.stacks),
            "stacks_sha256": sha256_file(args.stacks),
            "validation_metrics": str(args.validation_metrics),
            "validation_metrics_sha256": sha256_file(args.validation_metrics),
        },
        "coverage": result,
        "interpretation": "If even the closest posterior samples remain several pixels from the official track, fixed-orbit and sparse-posterior scans can dilute a real archival signal. This diagnoses orbit-extrapolation systematics but does not validate the object because the official orbit is post-discovery truth.",
    }
    args.out.write_text(json.dumps(json_ready(output), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(json_ready({
        "best_state": result["best_state"]["state_name"],
        "best_rms_pixel": result["best_state"]["rms_separation_pixel"],
        "best_max_pixel": result["best_state"]["max_separation_pixel"],
    }), separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
