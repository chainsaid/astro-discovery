"""Leave-one-ground-night-out validation for the joint PS1/TESS orbit."""
import argparse
import json
from pathlib import Path

import numpy as np

from orbit_fit import SkyObservation, json_ready
from orbit_state_fit import fit_state_orbit
from ps1_validate import OrbitPredictor


def tangent_separation(pred_ra, pred_dec, ra, dec):
    cos_dec = np.cos(np.radians(pred_dec))
    east = ((ra - pred_ra + 180.0) % 360.0 - 180.0) * cos_dec * 3600.0
    north = (dec - pred_dec) * 3600.0
    return float(east), float(north), float(np.hypot(east, north))


def assess_omitted(observation, fit):
    predictor = OrbitPredictor(
        fit["initial_state_ecliptic"],
        [observation.jd],
        margin_days=2.0,
        planetary=True,
    )
    pred_ra, pred_dec, _ = predictor.position(observation.jd)
    east, north, separation = tangent_separation(
        pred_ra, pred_dec, observation.ra_deg, observation.dec_deg
    )
    half_step = 0.01
    pred_east, pred_north = predictor.displacement_arcsec(
        observation.jd - half_step, observation.jd + half_step
    )
    pred_east_rate = pred_east / 3600.0 / (2.0 * half_step)
    pred_north_rate = pred_north / 3600.0 / (2.0 * half_step)
    cos_dec = np.cos(np.radians(observation.dec_deg))
    observed_east_rate = observation.dra_deg_day * cos_dec
    return {
        "label": observation.label,
        "position_residual_arcsec": [east, north],
        "position_separation_arcsec": separation,
        "rate_residual_deg_day": [
            float(pred_east_rate - observed_east_rate),
            float(pred_north_rate - observation.ddec_deg_day),
        ],
        "elements": fit["elements"],
        "chi2": fit["chi2"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation", type=Path, default=Path("ps1-validation-exact-metrics.json"))
    parser.add_argument("--out", type=Path, default=Path("ps1-orbit-validation-exact-metrics.json"))
    parser.add_argument("--max-nfev", type=int, default=100)
    args = parser.parse_args()

    data = json.loads(args.validation.read_text(encoding="utf-8"))
    observations = [SkyObservation(**row) for row in data["input_observations"]]
    ground = [row for row in observations if row.label.startswith("ps1-")]
    initial_state = data["final_planetary_state_fit"]["initial_state_ecliptic"]
    rows = []
    for omitted in ground:
        reduced = [row for row in observations if row.label != omitted.label]
        fit, _ = fit_state_orbit(
            reduced,
            initial_state,
            position_sigma_arcsec=10.5,
            planetary=True,
            max_nfev=args.max_nfev,
        )
        rows.append(assess_omitted(omitted, fit))
    independent_rows = [row for row in rows if row["label"] != "ps1-anchor-2010-11-17"]
    anchor_rows = [row for row in rows if row["label"] == "ps1-anchor-2010-11-17"]
    output = {
        "mode": "leave-one-ground-night-out planetary Cartesian orbit validation",
        "ground_night_count": len(rows),
        "omitted_night_results": rows,
        "independent_omitted_night_results": independent_rows,
        "anchor_selection_dependent_diagnostic": anchor_rows[0] if anchor_rows else None,
        "median_position_separation_arcsec": float(np.median([row["position_separation_arcsec"] for row in independent_rows])) if independent_rows else None,
        "max_position_separation_arcsec": float(max(row["position_separation_arcsec"] for row in independent_rows)) if independent_rows else None,
        "limitations": [
            "Only a small number of compressed ground-night observations are available, so omitting one leaves little ground-arc leverage.",
            "The 2010 anchor residual is not counted as independent validation because the later tracks were selected using that anchor.",
            "The force model includes major planets and observation-specific TESS/topocentric observer states, but the local least-squares refit is a validation diagnostic rather than a posterior sample or calibrated covariance.",
        ],
    }
    args.out.write_text(json.dumps(json_ready(output), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(json_ready({
        "median_position_separation_arcsec": output["median_position_separation_arcsec"],
        "max_position_separation_arcsec": output["max_position_separation_arcsec"],
        "labels": [row["label"] for row in independent_rows],
        "anchor_diagnostic_arcsec": output["anchor_selection_dependent_diagnostic"]["position_separation_arcsec"] if output["anchor_selection_dependent_diagnostic"] else None,
    }), separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
