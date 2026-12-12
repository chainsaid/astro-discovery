"""Build TESS observer-state-complete inputs from image-level measurements."""
import argparse
import json
from pathlib import Path

import numpy as np

from orbit_fit import json_ready
from tess_ephemeris import TessEphemeris


def build_rows(measurement_paths, scan_metric_paths):
    rows = []
    for measurement_path, scan_path in zip(measurement_paths, scan_metric_paths):
        measurement = json.loads(Path(measurement_path).read_text(encoding="utf-8"))
        scan = json.loads(Path(scan_path).read_text(encoding="utf-8"))
        row = dict(measurement["observation"])
        tmin, tmax = scan["time_offset_range_days"]
        row["rate_half_step_day"] = float((float(tmax) - float(tmin)) / 2.0)
        row["rate_minus_offset_day"] = float(tmin)
        row["rate_plus_offset_day"] = float(tmax)
        row["measurement_covariance"] = measurement["measurement"]["covariance_measurement"]
        row["measurement_lineage"] = measurement.get("candidate_lineage")
        row["position_sigma_arcsec"] = None
        row["rate_sigma_deg_day"] = None
        rows.append(row)
    windows = [
        (
            row["jd"] + float(row["rate_minus_offset_day"]) - 0.25,
            row["jd"] + float(row["rate_plus_offset_day"]) + 0.25,
        )
        for row in rows
    ]
    ephemeris = TessEphemeris.load_windows(windows)
    for row in rows:
        position, velocity = ephemeris.state_ecliptic(row["jd"])
        row["observer_position_ecliptic_au"] = [float(x) for x in position]
        row["observer_velocity_ecliptic_au_day"] = [float(x) for x in velocity]
        minus_position, minus_velocity = ephemeris.state_ecliptic(row["jd"] + float(row["rate_minus_offset_day"]))
        plus_position, plus_velocity = ephemeris.state_ecliptic(row["jd"] + float(row["rate_plus_offset_day"]))
        row["observer_rate_minus_position_ecliptic_au"] = [float(x) for x in minus_position]
        row["observer_rate_minus_velocity_ecliptic_au_day"] = [float(x) for x in minus_velocity]
        row["observer_rate_plus_position_ecliptic_au"] = [float(x) for x in plus_position]
        row["observer_rate_plus_velocity_ecliptic_au_day"] = [float(x) for x in plus_velocity]
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--measurement", nargs=3, action="append", required=True,
                        metavar=("LABEL", "MEASUREMENT_JSON", "SCAN_METRICS"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = build_rows(
        [measurement for _, measurement, _ in args.measurement],
        [scan for _, _, scan in args.measurement],
    )
    for row, (label, _, _) in zip(rows, args.measurement):
        row["label"] = label
    args.out.write_text(json.dumps(json_ready(rows), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"rows": len(rows), "labels": [row["label"] for row in rows]}, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
