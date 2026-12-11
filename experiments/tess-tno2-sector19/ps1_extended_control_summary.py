"""Summarize displaced-corridor controls for extended PS1 validation."""
import argparse
import json
from pathlib import Path

import numpy as np

from orbit_fit import json_ready


def summarize(path):
    metrics = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = metrics["accepted_tracks"]
    residuals = [float(row["residual_arcsec"]) for row in rows]
    recovery = metrics["post_scan_mpec_recovery"]
    new_dates = set(recovery.get("newly_matched_dates", []))
    new_rows = [
        row for row in rows
        if row.get("mpec_match") and row["mpec_match"].get("date_utc") in new_dates and row["mpec_match"].get("separation_arcsec", 999.0) < 1.0
    ]
    new_residuals = [float(row["residual_arcsec"]) for row in new_rows]
    return {
        "metrics_file": str(path),
        "control_offset_arcsec": metrics.get("control_offset_arcsec"),
        "scanned_night_count": metrics["query"]["scanned_night_count"],
        "accepted_track_count": len(rows),
        "accepted_track_count_before_dedupe": metrics["accepted_track_count_before_dedupe"],
        "strong_accepted_count": sum(bool(row["strong_accepted"]) for row in rows),
        "well_sampled_track_count": sum(bool(row["well_sampled_track"]) for row in rows),
        "residual_lt_10_arcsec_count": sum(value < 10.0 for value in residuals),
        "residual_lt_20_arcsec_count": sum(value < 20.0 for value in residuals),
        "min_residual_arcsec": min(residuals, default=None),
        "median_residual_arcsec": float(np.median(residuals)) if residuals else None,
        "matched_mpec_date_count": recovery["matched_date_count"],
        "newly_matched_date_count": recovery.get("newly_matched_date_count"),
        "newly_matched_residual_lt_10_arcsec_count": sum(value < 10.0 for value in new_residuals),
        "newly_matched_max_residual_arcsec": max(new_residuals, default=None),
        "non_target_accepted_track_count": recovery["non_target_accepted_track_count"],
    }


def run(args):
    target = summarize(args.target_metrics)
    controls = [summarize(path) for path in args.control_metrics]
    output = {
        "mode": "displaced-corridor diagnostics for extended posterior-guided PS1 scan",
        "target": target,
        "controls": controls,
        "control_totals": {
            "control_count": len(controls),
            "accepted_track_count": sum(row["accepted_track_count"] for row in controls),
            "accepted_track_count_before_dedupe": sum(row["accepted_track_count_before_dedupe"] for row in controls),
            "strong_accepted_count": sum(row["strong_accepted_count"] for row in controls),
            "residual_lt_10_arcsec_count": sum(row["residual_lt_10_arcsec_count"] for row in controls),
            "residual_lt_20_arcsec_count": sum(row["residual_lt_20_arcsec_count"] for row in controls),
            "matched_mpec_date_count": sum(row["matched_mpec_date_count"] for row in controls),
        },
        "limitations": [
            "Displaced corridors reuse nearby sky and the same exposure cadence, so they are local diagnostics rather than independent all-sky false-alarm trials.",
            "A constant sky offset is not a physical orbit; it tests chance moving-catalog alignments in neighboring posterior-like corridors.",
            "Four directional controls do not constitute a formal moving-population false-alarm model.",
        ],
    }
    args.out.write_text(json.dumps(json_ready(output), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(json_ready({"target": target, "control_totals": output["control_totals"]}), separators=(",", ":"), allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-metrics", type=Path, default=Path("ps1-extended-validation-metrics.json"))
    parser.add_argument("--control-metrics", type=Path, nargs="+", default=[
        Path("ps1-extended-control-east180-metrics.json"),
        Path("ps1-extended-control-north180-metrics.json"),
        Path("ps1-extended-control-eastm180-metrics.json"),
        Path("ps1-extended-control-northm180-metrics.json"),
    ])
    parser.add_argument("--out", type=Path, default=Path("ps1-extended-control-summary-metrics.json"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
