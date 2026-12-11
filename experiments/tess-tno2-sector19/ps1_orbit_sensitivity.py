"""Sensitivity of the extended PS1 orbit fit to TESS and rate constraints."""
import argparse
import dataclasses
import json
import multiprocessing
import re
from pathlib import Path

import numpy as np

from orbit_fit import dense_two_body_span, json_ready, orbit_elements
from orbit_state_fit import fit_state_orbit
from ps1_extended_orbit_refit import select_extension_tracks, sky_observation_from_json
from ps1_validate import track_observation


def position_only(observation):
    row = dataclasses.replace(observation, measure_rate=False)
    if row.measurement_covariance is not None:
        covariance = np.asarray(row.measurement_covariance, dtype=float)
        sigma = float(np.sqrt(max(np.mean(np.diag(covariance)[:2]), 1e-12)))
        row = dataclasses.replace(row, measurement_covariance=None, position_sigma_arcsec=sigma, measure_rate=False)
    return row


def fit_payload(payload):
    name, observations, initial_state, max_nfev = payload
    fit, vector = fit_state_orbit(
        observations,
        initial_state,
        light_time=True,
        planetary=True,
        max_nfev=max_nfev,
    )
    state_jd = float(initial_state["jd"])
    common_jd = 2461200.5
    dense = dense_two_body_span(
        vector[:3],
        vector[3:],
        common_jd - state_jd - 1.0,
        common_jd - state_jd + 1.0,
        planetary=True,
        reference_jd=state_jd,
    )
    common_state = dense(common_jd - state_jd)
    return {
        "name": name,
        "chi2": fit["chi2"],
        "dof": fit["dof"],
        "physical": fit["physical"],
        "optimizer_success": bool(fit["optimizer"]["success"]),
        "elements": fit["elements"],
        "elements_at_mpec_epoch": orbit_elements(common_state[:3], common_state[3:]),
    }


def build_inputs(args):
    ps1_metrics = json.loads(args.ps1_metrics.read_text(encoding="utf-8"))
    scan_metrics = json.loads(args.scan_metrics.read_text(encoding="utf-8"))
    input_rows = ps1_metrics["input_observations"]
    original = [sky_observation_from_json(row) for row in input_rows]
    original_dates = set()
    for row in input_rows:
        original_dates.update(re.findall(r"20\d\d-\d\d-\d\d", row["label"]))
    extension = []
    for date, result in select_extension_tracks(scan_metrics, args.residual_limit_arcsec):
        if date not in original_dates:
            extension.append(track_observation(result["track"], rate_sigma=args.rate_sigma))
    return ps1_metrics, sorted([*original, *extension], key=lambda row: row.jd)


def run(args):
    ps1_metrics, observations = build_inputs(args)
    initial = ps1_metrics["final_planetary_state_fit"]["initial_state_ecliptic"]
    ps1_only = [row for row in observations if row.label.startswith("ps1-")]
    variants = [
        ("all_position_rate", observations),
        ("all_position_only", [position_only(row) for row in observations]),
        ("ps1_only_position_rate", ps1_only),
        ("ps1_only_position_only", [position_only(row) for row in ps1_only]),
    ]
    payloads = [(name, rows, initial, args.max_nfev) for name, rows in variants]
    with multiprocessing.Pool(processes=min(len(payloads), args.workers)) as pool:
        rows = pool.map(fit_payload, payloads)
    official_a = 63.2191819
    for row in rows:
        row["official_semimajor_axis_difference_at_mpec_epoch_au"] = float(row["elements_at_mpec_epoch"]["semimajor_axis_au"] - official_a)
        row["observation_count"] = len(next(item[1] for item in payloads if item[0] == row["name"]))
    output = {
        "mode": "orbit-weighting sensitivity diagnostics for extended TESS+PS1 fit",
        "variants": rows,
        "official_semimajor_axis_au": official_a,
        "limitations": [
            "PS1 observations are compressed within-night linear tracks rather than individual detections.",
            "Position-only TESS constraints use diagonal position covariances and discard measured-rate information.",
            "These variants diagnose weighting sensitivity but are not independent orbit solutions or posterior samples.",
            "Official element comparisons use osculating solar-only elements propagated to the MPEC epoch; native fit-state-epoch elements are retained only for reproducibility.",
        ],
    }
    args.out.write_text(json.dumps(json_ready(output), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(json_ready({row["name"]: {
        "a_au": row["elements_at_mpec_epoch"]["semimajor_axis_au"],
        "official_a_difference_au": row["official_semimajor_axis_difference_at_mpec_epoch_au"],
        "chi2": row["chi2"],
        "dof": row["dof"],
    } for row in rows}), separators=(",", ":"), allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ps1-metrics", type=Path, default=Path("ps1-validation-imagelevel-metrics.json"))
    parser.add_argument("--scan-metrics", type=Path, default=Path("ps1-extended-validation-metrics.json"))
    parser.add_argument("--residual-limit-arcsec", type=float, default=20.0)
    parser.add_argument("--rate-sigma", type=float, default=0.0015)
    parser.add_argument("--max-nfev", type=int, default=240)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("ps1-orbit-sensitivity-metrics.json"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
