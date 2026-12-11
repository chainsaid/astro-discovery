"""Nearby-field false-match calibration for the PS1 moving-track validation.

For every strong archival track accepted in the real validation, repeat the same
within-night moving-pair/track search in nearby catalog cones.  The control
predictor is shifted with the query center, so acceptance means a chance track
passing the same direction, rate, linearity, and orbit-residual cuts—not merely
a detection far from the target prediction.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from orbit_fit import json_ready
from ps1_validate import OrbitPredictor, query_cone, unique_rows, validate_night


class OffsetPredictor:
    """Sky-position offset wrapper preserving the base orbit's displacements."""

    def __init__(self, base, east_arcsec, north_arcsec):
        self.base = base
        self.east_arcsec = float(east_arcsec)
        self.north_arcsec = float(north_arcsec)

    def position(self, jd):
        ra, dec, distance = self.base.position(jd)
        cos_dec = np.cos(np.radians(dec))
        return (
            float(ra + self.east_arcsec / (3600.0 * cos_dec)),
            float(dec + self.north_arcsec / 3600.0),
            distance,
        )

    def displacement_arcsec(self, jd0, jd1):
        return self.base.displacement_arcsec(jd0, jd1)


def control_offsets(radius_arcsec, count=8):
    angles = 2.0 * np.pi * np.arange(int(count)) / int(count)
    return [
        (float(radius_arcsec) * float(np.cos(angle)), float(radius_arcsec) * float(np.sin(angle)))
        for angle in angles
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation", type=Path, default=Path("ps1-validation-exact-metrics.json"))
    parser.add_argument("--cache-dir", type=Path, default=Path("ps1-cache"))
    parser.add_argument("--offset-arcsec", type=float, default=180.0, help="legacy single radius used when --offset-radii-arcsec is not set")
    parser.add_argument("--offset-radii-arcsec", default=None, help="comma-separated control radii")
    parser.add_argument("--direction-count", type=int, default=8)
    parser.add_argument("--residual-limit-arcsec", type=float, default=60.0)
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("ps1-false-match-metrics.json"))
    args = parser.parse_args()

    validation = json.loads(args.validation.read_text(encoding="utf-8"))
    state = validation["final_planetary_state_fit"]["initial_state_ecliptic"]
    strong_nights = {
        int(key) for key, row in validation["followup_nights"].items()
        if row.get("accepted") and row.get("well_sampled_track")
    }
    queries = {
        int(row["night"]): row
        for row in validation["followup_queries"]
        if int(row["night"]) in strong_nights
    }
    if not queries:
        raise RuntimeError("validation has no strong PS1 tracks to calibrate")

    center_jds = [
        validation["followup_nights"][str(night)]["track"]["center_jd"]
        for night in sorted(queries)
    ]
    base_predictor = OrbitPredictor(state, center_jds, margin_days=2.0, planetary=True)
    radii = [float(args.offset_arcsec)] if args.offset_radii_arcsec is None else [
        float(x) for x in str(args.offset_radii_arcsec).split(",") if x.strip()
    ]
    offsets = [
        (radius, east, north)
        for radius in radii
        for east, north in control_offsets(radius, count=args.direction_count)
    ]
    trials = []
    accepted = 0
    strong_accepted = 0
    for night, query in sorted(queries.items()):
        real = validation["followup_nights"][str(night)]
        center_jd = real["track"]["center_jd"]
        base_ra, base_dec, _ = base_predictor.position(center_jd)
        cos_dec = np.cos(np.radians(base_dec))
        for radius, east, north in offsets:
            control_ra = float(base_ra + east / (3600.0 * cos_dec))
            control_dec = float(base_dec + north / 3600.0)
            rows, cache_path, source = query_cone(
                control_ra,
                control_dec,
                validation["followup_queries"][0]["radius_deg"] if "radius_deg" in validation["followup_queries"][0] else 0.025,
                args.cache_dir,
                cache_only=args.cache_only,
            )
            rows = unique_rows(rows)
            predictor = OffsetPredictor(base_predictor, east, north)
            if rows:
                result = validate_night(
                    rows,
                    predictor,
                    residual_limit_arcsec=args.residual_limit_arcsec,
                    reference_rows=rows,
                    night=night,
                )
            else:
                result = {"accepted": False, "reason": "missing control cone data"}
            is_accepted = bool(result.get("accepted"))
            is_strong = bool(result.get("well_sampled_track"))
            accepted += int(is_accepted)
            strong_accepted += int(is_strong)
            trials.append({
                "night": int(night),
                "offset_radius_arcsec": float(radius),
                "offset_east_arcsec": float(east),
                "offset_north_arcsec": float(north),
                "query_ra_deg": control_ra,
                "query_dec_deg": control_dec,
                "rows": len(rows),
                "source": source,
                "accepted": is_accepted,
                "well_sampled_track": is_strong,
                "reason": result.get("reason"),
                "residual_arcsec": result.get("residual_arcsec"),
                "direction_dot": result.get("direction_dot"),
                "rate_ratio": result.get("rate_ratio"),
                "rate_chi2": result.get("rate_chi2"),
                "track_point_count": len(result.get("track", {}).get("detections", [])),
                "cache": cache_path,
            })

    trial_count = len(trials)
    output = {
        "mode": "nearby-field Pan-STARRS moving-track false-match calibration",
        "validation": str(args.validation),
        "offset_radii_arcsec": [float(x) for x in radii],
        "direction_count": int(args.direction_count),
        "strong_validation_nights": sorted(strong_nights),
        "trial_count": trial_count,
        "accepted_count": accepted,
        "strong_accepted_count": strong_accepted,
        "accepted_rate_one_sided": float((accepted + 1.0) / (trial_count + 1.0)),
        "strong_accepted_rate_one_sided": float((strong_accepted + 1.0) / (trial_count + 1.0)),
        "trials": trials,
        "limitations": [
            "Controls reuse the same nights in nearby fields, so they calibrate crowded-field catalog associations but are not fully independent sky trials.",
            "Control predictors are shifted with the query center, preserving the target direction/rate while removing the true object from the expected position.",
        ],
    }
    args.out.write_text(json.dumps(json_ready(output), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(json_ready({
        "trial_count": trial_count,
        "accepted_count": accepted,
        "strong_accepted_count": strong_accepted,
        "strong_accepted_rate_one_sided": output["strong_accepted_rate_one_sided"],
    }), separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
