"""Extrapolate the benchmark GPU scan to the Han-style survey scale."""
import argparse
import json
import math
from pathlib import Path

from orbit_fit import json_ready


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan-metrics", nargs="+", type=Path, required=True)
    parser.add_argument("--chain-metrics", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("survey-scaling-metrics.json"))
    parser.add_argument("--full-ccd-width", type=int, default=2048)
    parser.add_argument("--margin", type=int, default=8)
    parser.add_argument("--survey-ccds", type=int, default=572)
    parser.add_argument("--paper-h200-seconds-per-ccd", type=float, default=90.0)
    args = parser.parse_args()

    rows = []
    for path in args.scan_metrics:
        metrics = json.loads(path.read_text(encoding="utf-8"))
        normalized = metrics["two_stage_normalized_scan"]
        scan_seconds = float(metrics["forward_time"]["scan_seconds"])
        normalized_seconds = float(normalized["normalization_seconds"])
        interior = math.sqrt(float(normalized["position_count"]))
        rows.append({
            "metrics": str(path),
            "sector": metrics.get("sector"),
            "scan_seconds": scan_seconds,
            "cube_scan_plus_normalization_seconds": normalized_seconds,
            "total_forward_seconds_including_calibration": scan_seconds + normalized_seconds,
            "interior_positions": int(normalized["position_count"]),
            "interior_width_estimate": float(interior),
            "velocities": int(normalized["velocity_count"]),
            "trials": int(normalized["trial_count"]),
            "retained_bins": int(metrics["retained_bins"]),
        })
    mean_seconds = sum(row["total_forward_seconds_including_calibration"] for row in rows) / len(rows)
    mean_trials = sum(row["trials"] for row in rows) / len(rows)
    mean_positions = sum(row["interior_positions"] for row in rows) / len(rows)
    full_positions = (args.full_ccd_width - 2 * args.margin) ** 2
    position_factor = full_positions / mean_positions
    full_ccd_trials = mean_trials * position_factor
    throughput = mean_trials / mean_seconds
    full_ccd_seconds = mean_seconds * position_factor
    survey_trials = full_ccd_trials * args.survey_ccds
    survey_gpu_hours = full_ccd_seconds * args.survey_ccds / 3600.0
    chain = json.loads(args.chain_metrics.read_text(encoding="utf-8")) if args.chain_metrics else {}
    bootstrap_count = int(chain.get("bootstrap_count", 1000))
    bootstrap_exceedances = int(chain.get("bootstrap_exceedances_chi2_le_observed", 0))
    output = {
        "mode": "GPU all-sky scan scaling and trials-budget estimate",
        "benchmark_rows": rows,
        "mean_benchmark": {
            "seconds_per_85x85_cutout": mean_seconds,
            "trials_per_85x85_cutout": mean_trials,
            "positions_per_cutout": mean_positions,
            "trials_per_second_t4": throughput,
        },
        "full_ccd_extrapolation": {
            "full_ccd_width_pixels": args.full_ccd_width,
            "interior_width_pixels": args.full_ccd_width - 2 * args.margin,
            "position_count": int(full_positions),
            "position_area_factor": position_factor,
            "trials_per_ccd_sector": full_ccd_trials,
            "estimated_t4_seconds_per_ccd_sector": full_ccd_seconds,
            "paper_h200_seconds_per_ccd_sector": args.paper_h200_seconds_per_ccd,
        },
        "survey_extrapolation": {
            "ccd_sector_count": args.survey_ccds,
            "position_velocity_trials": survey_trials,
            "estimated_single_t4_gpu_hours": survey_gpu_hours,
            "estimated_single_t4_gpu_days": survey_gpu_hours / 24.0,
            "paper_h200_gpu_hours": args.paper_h200_seconds_per_ccd * args.survey_ccds / 3600.0,
        },
        "false_alarm_context": {
            "raw_scan_trials_are_not_independent": True,
            "benchmark_chain_bootstrap_method": chain.get("bootstrap_method", "independent random bootstrap mixtures of per-epoch control trials"),
            "benchmark_chain_bootstrap_count": bootstrap_count,
            "benchmark_chain_bootstrap_exceedances": bootstrap_exceedances,
            "benchmark_chain_control_ensemble_rate": chain.get("bootstrap_empirical_exceedance_rate"),
            "benchmark_chain_exact_control_ensemble": chain.get("bootstrap_is_exact_control_ensemble", False),
            "benchmark_chain_synchronized_control_count": chain.get("trial_count"),
            "benchmark_chain_synchronized_empirical_rate": chain.get("empirical_exceedance_rate"),
            "benchmark_chain_control_rate_caveat": "Cartesian control-chain combinations reuse a small number of correlated per-sector scramble realizations, so ensemble rates are conditional diagnostics rather than fresh-scramble upper bounds.",
            "paper_scan_control_note": "Han et al. report 4064 forward detections and 3610 control detections before linking, showing that single-scan detections are dominated by artifacts/asteroids; cross-sector orbital consistency is the relevant false-alarm test.",
        },
        "limitations": "This is a hardware/data-volume scaling estimate, not a completed all-sky search. Full-CCD scanning requires spatial tiling because the dense position-velocity cube cannot reside in GPU memory. Static-sky fitting, FFI download/calibration, scattered-light rejection, linking, and archival validation are additional costs not included in the GPU scan timing.",
    }
    args.out.write_text(json.dumps(json_ready(output), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(json_ready(output["survey_extrapolation"] | output["full_ccd_extrapolation"]), separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
