"""Compare pre/post-lineage posteriors and their observation-time predictions."""
import argparse
import json
from pathlib import Path

import numpy as np

from blind_search import json_ready
from orbit_ephemeris import ephemeris_from_state

ELEMENTS = [
    "semimajor_axis_au",
    "eccentricity",
    "inclination_deg",
    "perihelion_au",
    "heliocentric_distance_au",
]


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sky_separation_arcsec(a, b):
    dec = np.radians(0.5 * (float(a["dec_deg"]) + float(b["dec_deg"])))
    east = ((float(a["ra_deg"]) - float(b["ra_deg"]) + 180.0) % 360.0 - 180.0) * np.cos(dec) * 3600.0
    north = (float(a["dec_deg"]) - float(b["dec_deg"])) * 3600.0
    return float(np.hypot(east, north))


def compare_posteriors(before_path, after_path):
    before = load_json(before_path)
    after = load_json(after_path)
    before_fit = before["planetary_state_least_squares"]
    after_fit = after["planetary_state_least_squares"]
    elements = {}
    for key in ELEMENTS:
        old = float(before_fit["elements"][key])
        new = float(after_fit["elements"][key])
        summary = after["planetary_state_posterior"].get("orbital_element_summary", {}).get(key, {})
        scale = max(float(summary.get("sigma68_high", 0.0)), float(summary.get("sigma68_low", 0.0)), 1e-12)
        elements[key] = {
            "before": old,
            "after": new,
            "delta": new - old,
            "abs_delta_over_after_sigma68": abs(new - old) / scale,
        }
    input_before = {row["label"]: row for row in before["input_observations"]}
    input_after = {row["label"]: row for row in after["input_observations"]}
    lineage = {
        label: (input_after[label].get("measurement_lineage") or {}).get("selection")
        for label in ("s19", "s59", "s73")
        if label in input_after
    }
    tess_position_delta_arcsec = {}
    for label in lineage:
        old = input_before[label]
        new = input_after[label]
        dec = np.radians(0.5 * (old["dec_deg"] + new["dec_deg"]))
        east = ((new["ra_deg"] - old["ra_deg"] + 180.0) % 360.0 - 180.0) * np.cos(dec) * 3600.0
        north = (new["dec_deg"] - old["dec_deg"]) * 3600.0
        tess_position_delta_arcsec[label] = float(np.hypot(east, north))
    jd_values = sorted({float(row["jd"]) for row in after["input_observations"]} | {
        2460311.0, 2461052.0, 2461270.0,
    })
    before_ephem = ephemeris_from_state(
        before_fit["initial_state_ecliptic"], jd_values,
        light_time=bool(before_fit.get("light_time", True)), planetary=True,
    )
    after_ephem = ephemeris_from_state(
        after_fit["initial_state_ecliptic"], jd_values,
        light_time=bool(after_fit.get("light_time", True)), planetary=True,
    )
    separations = [sky_separation_arcsec(a, b) for a, b in zip(before_ephem, after_ephem)]
    separation_rows = [
        {"jd": float(jd), "separation_arcsec": float(separation)}
        for jd, separation in zip(jd_values, separations)
    ]
    return {
        "schema": "tno2-posterior-lineage-comparison-v1",
        "mode": "pre-lineage versus blind-chain-lineage posterior comparison",
        "before_posterior": str(before_path),
        "after_posterior": str(after_path),
        "least_squares_elements": elements,
        "tess_input_position_delta_arcsec": tess_position_delta_arcsec,
        "tess_input_lineage": lineage,
        "least_squares_ephemeris_separation_arcsec": {
            "count": len(separations),
            "median": float(np.median(separations)),
            "max": float(np.max(separations)),
            "rows": separation_rows,
        },
        "posterior_samples": {
            "before": int(before["planetary_state_posterior"]["sample_count"]),
            "after": int(after["planetary_state_posterior"]["sample_count"]),
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = json_ready(compare_posteriors(args.before, args.after))
    args.out.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result["least_squares_ephemeris_separation_arcsec"], separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
