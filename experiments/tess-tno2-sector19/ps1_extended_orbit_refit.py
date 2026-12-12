"""Refit the TESS+PS1 orbit after adding independently scanned PS1 nights."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import multiprocessing
from astropy.time import Time

from orbit_fit import SkyObservation, dense_two_body_span, json_ready, orbit_elements
from orbit_state_fit import evaluate_state, fit_state_orbit
from ps1_validate import track_observation

OBSERVATION_KEYS = set(SkyObservation.__dataclass_fields__)


def sky_observation_from_json(row):
    return SkyObservation(**{key: row[key] for key in OBSERVATION_KEYS if key in row})


def observation_date(track):
    return Time(float(track["center_mjd"]), format="mjd").iso[:10]


def select_extension_tracks(scan_metrics, residual_limit_arcsec=20.0, require_strong=False):
    selected = []
    for result in scan_metrics["accepted_tracks"]:
        if result["residual_arcsec"] >= residual_limit_arcsec:
            continue
        if require_strong and not result["strong_accepted"]:
            continue
        track = result["track"]
        selected.append((observation_date(track), result))
    return selected


def compact_epoch_rows(fit):
    rows = []
    for row in fit["epochs"]:
        residual = row["position_residual_arcsec"]
        rows.append({
            "label": row["label"],
            "east_residual_arcsec": residual[0],
            "north_residual_arcsec": residual[1],
            "total_residual_arcsec": float(np.hypot(residual[0], residual[1])),
        })
    return rows


def leave_one_out_worker(payload):
    observations, omitted, initial_state, max_nfev = payload
    fit, vector = fit_state_orbit(
        observations,
        initial_state,
        light_time=True,
        planetary=True,
        max_nfev=max_nfev,
    )
    state = fit["initial_state_ecliptic"]
    prediction = evaluate_state(
        [omitted],
        state["jd"],
        vector[:3],
        vector[3:],
        light_time=True,
        planetary=True,
    )
    residual = prediction["epochs"][0]["position_residual_arcsec"]
    return {
        "label": omitted.label,
        "east_residual_arcsec": residual[0],
        "north_residual_arcsec": residual[1],
        "total_residual_arcsec": float(np.hypot(residual[0], residual[1])),
        "fit_chi2": fit["chi2"],
        "fit_dof": fit["dof"],
        "optimizer_success": bool(fit["optimizer"]["success"]),
    }


def least_squares_scan_posterior_payload(fit, observations):
    state_jd = float(fit["initial_state_ecliptic"]["jd"])
    return {
        "mode": "least-squares-only Cartesian orbit scan input for strong-track sensitivity validation",
        "planetary_state_least_squares": fit,
        "planetary_state_posterior": {
            "best_state_vector": {
                "jd": state_jd,
                "r_au": fit["state_vector"]["r_au"],
                "v_au_day": fit["state_vector"]["v_au_day"],
            },
            "thinned_state_samples": [],
        },
        "input_observations": [observation.__dict__ for observation in observations],
    }


def refit(args):
    ps1_metrics = json.loads(args.ps1_metrics.read_text(encoding="utf-8"))
    scan_metrics = json.loads(args.scan_metrics.read_text(encoding="utf-8"))
    input_rows = ps1_metrics["input_observations"]
    original_observations = [sky_observation_from_json(row) for row in input_rows]
    original_dates = set()
    for row in input_rows:
        original_dates.update(re.findall(r"20\d\d-\d\d-\d\d", row["label"]))

    extension = []
    for date, result in select_extension_tracks(scan_metrics, args.residual_limit_arcsec, require_strong=args.require_strong):
        if date in original_dates:
            continue
        extension.append((date, result, track_observation(result["track"], rate_sigma=args.rate_sigma)))

    observations = sorted([*original_observations, *[row[2] for row in extension]], key=lambda row: row.jd)
    fit, vector = fit_state_orbit(
        observations,
        ps1_metrics["final_planetary_state_fit"]["initial_state_ecliptic"],
        light_time=True,
        planetary=True,
        max_nfev=args.max_nfev,
    )
    elements = fit["elements"]
    official = {
        "semimajor_axis_au": 63.2191819,
        "eccentricity": 0.4526575,
        "inclination_deg": 16.38455,
    }
    comparison = {
        "semimajor_axis_difference_au": float(elements["semimajor_axis_au"] - official["semimajor_axis_au"]),
        "eccentricity_difference": float(elements["eccentricity"] - official["eccentricity"]),
        "inclination_difference_deg": float(elements["inclination_deg"] - official["inclination_deg"]),
        "comparison_epoch": "native_fit_state_epoch_not_directly_comparable_to_mpec",
    }
    state_jd = float(ps1_metrics["final_planetary_state_fit"]["initial_state_ecliptic"]["jd"])
    mpec_epoch_jd = 2461200.5
    dense = dense_two_body_span(
        vector[:3],
        vector[3:],
        mpec_epoch_jd - state_jd - 1.0,
        mpec_epoch_jd - state_jd + 1.0,
        planetary=True,
        reference_jd=state_jd,
    )
    common_state = dense(mpec_epoch_jd - state_jd)
    common_elements = orbit_elements(common_state[:3], common_state[3:])
    comparison_at_mpec_epoch = {
        "epoch_jd_tt": mpec_epoch_jd,
        "semimajor_axis_difference_au": float(common_elements["semimajor_axis_au"] - official["semimajor_axis_au"]),
        "eccentricity_difference": float(common_elements["eccentricity"] - official["eccentricity"]),
        "inclination_difference_deg": float(common_elements["inclination_deg"] - official["inclination_deg"]),
    }
    epoch_rows = compact_epoch_rows(fit)
    extension_labels = {row[2].label for row in extension}
    leave_one_out = []
    if args.leave_one_out and extension:
        payloads = []
        for index, row in enumerate(extension):
            withheld = row[2]
            subset = [*original_observations, *[other[2] for j, other in enumerate(extension) if j != index]]
            subset = sorted(subset, key=lambda item: item.jd)
            payloads.append((subset, withheld, ps1_metrics["final_planetary_state_fit"]["initial_state_ecliptic"], args.leave_one_out_max_nfev))
        with multiprocessing.Pool(processes=min(len(payloads), args.leave_one_out_workers)) as pool:
            leave_one_out = pool.map(leave_one_out_worker, payloads)
    output = {
        "schema": "tno2-ps1-extended-orbit-refit-v2-lineage",
        "mode": "post-scan orbit refinement using residual-selected extended PS1 tracks; MPEC not used for selection",
        "scan_metrics": str(args.scan_metrics),
        "residual_selection_limit_arcsec": float(args.residual_limit_arcsec),
        "require_strong_accepted": bool(args.require_strong),
        "original_input_observation_count": len(original_observations),
        "input_observation_count": len(observations),
        "extension_observation_count": len(extension),
        "extension_dates": [row[0] for row in extension],
        "extension_strong_accepted_count": sum(bool(row[1]["strong_accepted"]) for row in extension),
        "fit": {
            **fit,
            "elements_at_mpec_epoch": common_elements,
            "common_state_vector": {
                "r_au": [float(x) for x in common_state[:3]],
                "v_au_day": [float(x) for x in common_state[3:]],
            },
            "epoch_residuals": epoch_rows,
            "extension_max_position_residual_arcsec": max(
                [row["total_residual_arcsec"] for row in epoch_rows if row["label"] in extension_labels],
                default=None,
            ),
        },
        "input_observations": [observation.__dict__ for observation in observations],
        "leave_one_extension_out": {
            "count": len(leave_one_out),
            "success_count": sum(row["optimizer_success"] for row in leave_one_out),
            "max_position_residual_arcsec": max([row["total_residual_arcsec"] for row in leave_one_out], default=None),
            "rows": leave_one_out,
        },
        "official_mpec_comparison": comparison,
        "official_mpec_comparison_at_mpec_epoch": comparison_at_mpec_epoch,
        "original_fit_elements": ps1_metrics["final_planetary_state_fit"]["elements"],
        "limitations": [
            "The extension tracks are compressed linear within-night observations, not raw image-level measurements.",
            "Residual selection uses the frozen pre-scan orbit and does not use MPEC positions, but the 20 arcsec tolerance is a benchmark choice rather than a formal discovery threshold.",
            "This fit still uses approximate local astrometric noise and is not the official MPC orbit solution.",
        ],
    }
    args.out.write_text(json.dumps(json_ready(output), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    if args.scan_posterior_out is not None:
        scan_posterior = least_squares_scan_posterior_payload(fit, observations)
        args.scan_posterior_out.write_text(json.dumps(json_ready(scan_posterior), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(json_ready({
        "extension_dates": output["extension_dates"],
        "chi2": fit["chi2"],
        "dof": fit["dof"],
        "a_au": elements["semimajor_axis_au"],
        "e": elements["eccentricity"],
        "i_deg": elements["inclination_deg"],
        "official_a_difference_au": comparison_at_mpec_epoch["semimajor_axis_difference_au"],
        "extension_max_position_residual_arcsec": output["fit"]["extension_max_position_residual_arcsec"],
        "leave_one_out_max_position_residual_arcsec": output["leave_one_extension_out"]["max_position_residual_arcsec"],
    }), separators=(",", ":"), allow_nan=False), flush=True)


def default_output_path(require_strong=False):
    if require_strong:
        return Path("ps1-extended-orbit-refit-strong-metrics.json")
    return Path("ps1-extended-orbit-refit-metrics.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ps1-metrics", type=Path, default=Path("ps1-validation-imagelevel-metrics.json"))
    parser.add_argument("--scan-metrics", type=Path, default=Path("ps1-extended-validation-metrics.json"))
    parser.add_argument("--residual-limit-arcsec", type=float, default=20.0)
    parser.add_argument("--require-strong", action="store_true")
    parser.add_argument("--rate-sigma", type=float, default=0.0015)
    parser.add_argument("--max-nfev", type=int, default=300)
    parser.add_argument("--leave-one-out", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--leave-one-out-max-nfev", type=int, default=180)
    parser.add_argument("--leave-one-out-workers", type=int, default=5)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--scan-posterior-out", type=Path, default=None)
    args = parser.parse_args()
    if args.out is None:
        args.out = default_output_path(args.require_strong)
    refit(args)


if __name__ == "__main__":
    main()
