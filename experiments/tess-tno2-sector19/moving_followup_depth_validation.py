"""Decompose mosaic followup scan selection losses from injection diagnostics."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import blind_search  # noqa: E402
from moving_followup_link import sha256_file  # noqa: E402
from moving_followup_mosaic import compact_write  # noqa: E402

EXPERIMENT = Path(__file__).resolve().parent
INJECTION = EXPERIMENT / "moving-followup-mosaic-injection-validation.json"
OUT = EXPERIMENT / "moving-followup-mosaic-depth-validation.json"
CONFUSION_DEFICIT_TOLERANCE = 0.1


def finite_median(values):
    values = [float(value) for value in values if value is not None]
    return float(np.median(values)) if values else None


def flux_entry(artifact, flux):
    return next(row for row in artifact["fluxes"] if float(row["flux"]) == float(flux))


def failed_correct_path_rows(entry):
    rows = []
    for trial in entry["trials"]:
        for epoch_label in ("s59", "s73"):
            diagnostics = [
                (name, row) for name, row in trial.get("window_scan_diagnostics", {}).items()
                if name == epoch_label or name.startswith(f"{epoch_label}-")
            ]
            for name, diagnostic in diagnostics:
                if diagnostic.get("detected_in_production_candidates"):
                    continue
                correct_path = diagnostic.get("correct_path") or {}
                selection = correct_path.get("scan_selection") or {}
                scan_row = selection.get("scan_velocity_row") or {}
                correct_snr = correct_path.get("raw_matched_filter_snr")
                peak_snr = scan_row.get("raw_matched_filter_snr")
                below_peak = (
                    correct_snr is not None and peak_snr is not None
                    and float(correct_snr - peak_snr) < -CONFUSION_DEFICIT_TOLERANCE
                )
                rows.append({
                    "trial_index": int(trial["trial_index"]),
                    "epoch_label": epoch_label,
                    "window_label": name,
                    "selection_loss": selection.get("selection_loss") or "unclassified_selection_loss",
                    "correct_snr": correct_snr,
                    "same_velocity_peak_snr": peak_snr,
                    "correct_minus_peak_snr": None if correct_snr is None or peak_snr is None else float(correct_snr - peak_snr),
                    "scan_row_matches_correct_position": bool(selection.get("scan_row_matches_correct_position")),
                    "cluster_rank": scan_row.get("cluster_rank"),
                    "scan_row_position_error_px": selection.get("scan_row_position_error_px"),
                    "below_same_velocity_peak": bool(below_peak),
                })
    return rows


def single_failure_other_epoch_detected_trials(entry):
    by_loss = defaultdict(list)
    for trial in entry["trials"]:
        if not trial.get("discovery_detected") or not trial.get("geometrically_possible"):
            continue
        failures = []
        for epoch_label in ("s59", "s73"):
            for name, diagnostic in trial.get("window_scan_diagnostics", {}).items():
                if not (name == epoch_label or name.startswith(f"{epoch_label}-")):
                    continue
                if not diagnostic.get("detected_in_production_candidates"):
                    loss = ((diagnostic.get("correct_path") or {}).get("scan_selection") or {}).get("selection_loss") or "unclassified_selection_loss"
                    failures.append((epoch_label, loss))
        if len(failures) != 1:
            continue
        epoch_label, loss = failures[0]
        other = "s73" if epoch_label == "s59" else "s59"
        if (trial.get("epoch_correct_detection") or {}).get(other):
            by_loss[loss].append(int(trial["trial_index"]))
    return {key: sorted(value) for key, value in sorted(by_loss.items())}


def depth_validation(injection_path=INJECTION, flux=1.5, out_path=OUT):
    artifact = json.loads(Path(injection_path).read_text())
    entry = flux_entry(artifact, flux)
    rows = failed_correct_path_rows(entry)
    selection_counts = Counter(row["selection_loss"] for row in rows)
    correct_snrs = np.array([row["correct_snr"] for row in rows if row["correct_snr"] is not None], dtype=float)
    peaks = np.array([row["same_velocity_peak_snr"] for row in rows if row["same_velocity_peak_snr"] is not None], dtype=float)
    deficits = np.array([row["correct_minus_peak_snr"] for row in rows if row["correct_minus_peak_snr"] is not None], dtype=float)
    high_snr_rows = [row for row in rows if row["correct_snr"] is not None and row["correct_snr"] >= 10.0]
    low_snr_rows = [row for row in rows if row["correct_snr"] is not None and row["correct_snr"] < 10.0]
    below_peak = [row for row in rows if row["below_same_velocity_peak"]]
    decomposition = entry["correct_path_scan_decomposition"]
    single_failure_trials = single_failure_other_epoch_detected_trials(entry)
    payload = blind_search.json_ready({
        "schema": "astro-moving-followup-mosaic-depth-validation-v1",
        "generated_by": "experiments/tess-tno2-sector19/moving_followup_depth_validation.py",
        "inputs": {
            "injection_artifact_sha256": sha256_file(injection_path),
            "flux": float(flux),
        },
        "parameters": {
            "correct_path_high_snr_threshold": 10.0,
            "same_velocity_peak_deficit_tolerance": CONFUSION_DEFICIT_TOLERANCE,
            "candidate_depth_limit": 10,
            "local_peak_position_radius_px": 5.0,
        },
        "failed_correct_paths": {
            "count": len(rows),
            "selection_loss_counts": dict(sorted(selection_counts.items())),
            "selection_loss_partition_sum": int(sum(selection_counts.values())),
            "unclassified_selection_losses": int(selection_counts.get("unclassified_selection_loss", 0)),
            "scan_row_position_mismatches": int(sum(not row["scan_row_matches_correct_position"] for row in rows)),
            "correct_below_same_velocity_peak": len(below_peak),
            "low_correct_path_snr_below_same_velocity_peak": int(sum(row["below_same_velocity_peak"] for row in low_snr_rows)),
            "high_correct_path_snr_below_same_velocity_peak": int(sum(row["below_same_velocity_peak"] for row in high_snr_rows)),
            "correct_snr_median": float(np.median(correct_snrs)) if len(correct_snrs) else None,
            "correct_snr_max": float(np.max(correct_snrs)) if len(correct_snrs) else None,
            "same_velocity_peak_snr_median": float(np.median(peaks)) if len(peaks) else None,
            "same_velocity_peak_snr_max": float(np.max(peaks)) if len(peaks) else None,
            "correct_minus_peak_snr_median": float(np.median(deficits)) if len(deficits) else None,
            "correct_minus_peak_snr_min": float(np.min(deficits)) if len(deficits) else None,
            "correct_minus_peak_snr_max": float(np.max(deficits)) if len(deficits) else None,
        },
        "high_snr_failure_subset": {
            "count": len(high_snr_rows),
            "selection_loss_counts": dict(sorted(Counter(row["selection_loss"] for row in high_snr_rows).items())),
        },
        "low_snr_failure_subset": {
            "count": len(low_snr_rows),
            "same_velocity_peak_snr_median": finite_median(row["same_velocity_peak_snr"] for row in low_snr_rows),
            "all_below_same_velocity_peak_with_tolerance": bool(all(row["below_same_velocity_peak"] for row in low_snr_rows)) if low_snr_rows else None,
        },
        "single_failed_epoch_other_epoch_detected_trials_by_loss": single_failure_trials,
        "source_decomposition": decomposition,
        "single_fix_upper_bounds": {
            "candidate_depth_trials": len(single_failure_trials.get("candidate_depth", [])),
            "edge_margin_trials": len(single_failure_trials.get("edge_seed_excluded", [])),
            "local_peak_suppression_trials": len(single_failure_trials.get("local_peak_suppression", [])),
            "velocity_position_confusion_trials": len(single_failure_trials.get("velocity_position_confusion", [])),
        },
        "limitations": [
            "selection-loss classes are mutually exclusive precedence classes, while same-velocity peak mismatch/deficit diagnostics are non-exclusive overlap measurements",
            "single-failure upper bounds indicate trials where fixing one epoch could plausibly expose an end-to-end chain; they do not guarantee detection, correct linking, or recovery",
            "the same-velocity peak is the production scan maximum at the nearest velocity grid point and can include noise or artifact power, so it is a confusion floor diagnostic rather than a physical flux measurement",
        ],
    })
    compact_write(payload, out_path)
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--injection", type=Path, default=INJECTION)
    parser.add_argument("--flux", type=float, default=1.5)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    payload = depth_validation(args.injection, flux=args.flux, out_path=args.out)
    print(json.dumps(payload["failed_correct_paths"], sort_keys=True))


if __name__ == "__main__":
    main()
