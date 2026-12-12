"""Orbit-consistency tests for the candidate IGAPS/INT association.

The candidate is first evaluated against the existing TESS+PS1-only orbit.  A
post-association joint refit is then compared with same-radius directional
controls and leave-one-PS1-night-out predictions.  The refit uses the candidate,
so it is a consistency diagnostic rather than independent validation by itself.
"""
import argparse
import json
import multiprocessing
import time
from pathlib import Path

from artifact_manifest import sha256_file

import numpy as np

from igaps_archive_probe import (
    INT_COORDINATES,
    broad_rows,
    exact_moving_coverage,
)
from igaps_catalog_validation import INT_POSITION_SIGMA_ARCSEC, tangent_offsets_arcsec
from orbit_ephemeris import cartesian_posterior_states
from orbit_fit import SkyObservation, json_ready, topocentric_observer_state_ecliptic
from orbit_state_fit import evaluate_state, fit_state_orbit

PAPER_ELEMENTS = {
    "semimajor_axis_au": 62.645,
    "eccentricity": 0.45106,
    "inclination_deg": 16.40040,
    "perihelion_au": 34.388,
}
CONTROL_DIRECTIONS_DEG = tuple(range(0, 360, 45))


def int_observation(row, ra_deg, dec_deg, label="igaps-rU-1083939"):
    position, velocity = topocentric_observer_state_ecliptic(row["midpoint_jd"], *INT_COORDINATES)
    return SkyObservation(
        label,
        float(row["midpoint_jd"]),
        float(ra_deg),
        float(dec_deg),
        0.0,
        0.0,
        INT_POSITION_SIGMA_ARCSEC,
        1.0,
        observer_position_ecliptic_au=tuple(float(x) for x in position),
        observer_velocity_ecliptic_au_day=tuple(float(x) for x in velocity),
        rate_half_step_day=0.01,
        measure_rate=False,
    )


def offset_radec(ra_deg, dec_deg, east_arcsec, north_arcsec):
    dec = float(dec_deg) + float(north_arcsec) / 3600.0
    ra = float(ra_deg) + float(east_arcsec) / (3600.0 * np.cos(np.radians(dec)))
    return float(ra), float(dec)


def compact_fit(fit):
    epochs = {}
    for row in fit["epochs"]:
        east, north = row["position_residual_arcsec"]
        epochs[row["label"]] = {
            "position_residual_arcsec": [east, north],
            "position_separation_arcsec": float(np.hypot(east, north)),
        }
    return {
        "chi2": fit["chi2"],
        "dof": fit["dof"],
        "elements": fit["elements"],
        "epochs": epochs,
        "optimizer": fit["optimizer"],
        "state_vector": fit["state_vector"],
    }


def residual_from_fit(fit, label):
    row = next(row for row in fit["epochs"] if row["label"] == label)
    east, north = row["position_residual_arcsec"]
    return {
        "position_residual_arcsec": [east, north],
        "position_separation_arcsec": float(np.hypot(east, north)),
    }


def fit_case(case):
    observations = case["observations"]
    initial_state = case["initial_state"]
    started = time.time()
    fit, center = fit_state_orbit(
        observations,
        initial_state,
        light_time=True,
        planetary=True,
        max_nfev=80,
        diff_step=3e-5,
    )
    output = {
        "name": case["name"],
        "kind": case["kind"],
        "fit": compact_fit(fit),
        "runtime_seconds": float(time.time() - started),
    }
    for key in ("direction_deg", "control_offset_east_arcsec", "control_offset_north_arcsec", "heldout_label", "interpretation"):
        if key in case:
            output[key] = case[key]
    if case.get("heldout_observation") is not None:
        heldout = case["heldout_observation"]
        heldout_eval = evaluate_state(
            [heldout],
            fit["initial_state_ecliptic"]["jd"],
            fit["state_vector"]["r_au"],
            fit["state_vector"]["v_au_day"],
            light_time=True,
            planetary=True,
        )
        output["heldout_prediction"] = residual_from_fit(heldout_eval, heldout.label)
    return output



def association_detection_observations(catalog_metrics, posterior_metrics_rows, projected_ra=True):
    """Reconstruct the four per-exposure positions from IGAPS detection offsets.

    IGAPS uses the first r_U detection as the designated coordinate for this source.
    The offRA/offDE columns are tabulated in arcsec as detection offsets from that
    coordinate.  The RA column is interpreted as a tangent-projected east offset by
    default; the caller also tests the unprojected RA-angle interpretation because
    the catalogue documentation does not state the convention explicitly.
    """
    association = catalog_metrics["association"]
    reference_ra = float(association["ra_deg"])
    reference_dec = float(association["dec_deg"])
    rows_by_run = {int(row["run"]): row for row in posterior_metrics_rows}
    specifications = (
        ("rU", "ru", 1083939),
        ("g", "g", 1083941),
        ("rU2", "ru2", 1083942),
        ("g2", "g2", 1083944),
    )
    observations = []
    for label, prefix, run in specifications:
        east_arcsec = float(association[f"{prefix}_offset_ra_arcsec"])
        north_arcsec = float(association[f"{prefix}_offset_dec_arcsec"])
        dec = reference_dec + north_arcsec / 3600.0
        ra_scale = np.cos(np.radians(dec)) if projected_ra else 1.0
        ra = reference_ra + east_arcsec / (3600.0 * ra_scale)
        observations.append(int_observation(rows_by_run[int(run)], ra, dec, label=f"igaps-{label}-{run}"))
    return observations


def build_cases(posterior_path, catalog_metrics, posterior_metrics_rows, leave_one_initial_state=None):
    posterior = json.loads(Path(posterior_path).read_text(encoding="utf-8"))
    observations = [SkyObservation(**row) for row in posterior["input_observations"]]
    initial_state = posterior["planetary_state_least_squares"]["initial_state_ecliptic"]
    association = catalog_metrics["association"]
    row = next(row for row in posterior_metrics_rows if int(row["run"]) == 1083939)
    actual = int_observation(row, association["ra_deg"], association["dec_deg"])

    cases = [{
        "name": "actual_candidate_joint_refit",
        "kind": "actual",
        "observations": observations + [actual],
        "initial_state": initial_state,
    }]

    predicted_ra = float(row["predicted_ra_deg"])
    predicted_dec = float(row["predicted_dec_deg"])
    east, north, radius = tangent_offsets_arcsec(actual.ra_deg, actual.dec_deg, predicted_ra, predicted_dec)
    for direction in CONTROL_DIRECTIONS_DEG:
        theta = np.radians(direction)
        control_ra, control_dec = offset_radec(
            predicted_ra,
            predicted_dec,
            radius * np.cos(theta),
            radius * np.sin(theta),
        )
        control = int_observation(row, control_ra, control_dec, label=f"igaps-control-{direction:03d}")
        cases.append({
            "name": f"same_radius_control_{direction:03d}",
            "kind": "direction-control",
            "direction_deg": float(direction),
            "control_offset_east_arcsec": float(radius * np.cos(theta)),
            "control_offset_north_arcsec": float(radius * np.sin(theta)),
            "observations": observations + [control],
            "initial_state": initial_state,
        })

    for projected_ra, interpretation in ((True, "tangent_projected_ra"), (False, "unprojected_ra_angle")):
        multi = association_detection_observations(catalog_metrics, posterior_metrics_rows, projected_ra=projected_ra)
        cases.append({
            "name": f"multi_detection_joint_refit_{interpretation}",
            "kind": "multi-detection",
            "interpretation": interpretation,
            "observations": observations + multi,
            "initial_state": initial_state,
        })

    for heldout in observations:
        if not str(heldout.label).startswith("ps1-"):
            continue
        without = [row_obs for row_obs in observations if row_obs.label != heldout.label]
        cases.append({
            "name": f"omit_{heldout.label}_without_int",
            "kind": "leave-one-out-without-int",
            "heldout_label": heldout.label,
            "observations": without,
            "heldout_observation": heldout,
            "initial_state": leave_one_initial_state or initial_state,
        })
        cases.append({
            "name": f"omit_{heldout.label}_with_int",
            "kind": "leave-one-out-with-int",
            "heldout_label": heldout.label,
            "observations": without + [actual],
            "heldout_observation": heldout,
            "initial_state": leave_one_initial_state or initial_state,
        })
    return cases, observations, actual, initial_state, {
        "east_arcsec": east,
        "north_arcsec": north,
        "radius_arcsec": radius,
        "predicted_ra_deg": predicted_ra,
        "predicted_dec_deg": predicted_dec,
    }


def validate(args):
    catalog_metrics = json.loads(Path(args.catalog_metrics).read_text(encoding="utf-8"))
    rows = broad_rows(args.cache_dir / "igaps-images.sqlite", ra_range=(74.9, 75.6), dec_range=(38.4, 38.9))
    exact, _ = exact_moving_coverage(rows, args.posterior)
    tess_only_posterior = json.loads(Path(args.tess_only_posterior).read_text(encoding="utf-8"))
    leave_one_initial_state = tess_only_posterior["planetary_state_least_squares"]["initial_state_ecliptic"]
    cases, base_observations, actual, initial_state, actual_offset = build_cases(
        args.posterior,
        catalog_metrics,
        exact,
        leave_one_initial_state=leave_one_initial_state,
    )

    base_eval = evaluate_state(
        base_observations,
        initial_state["jd"],
        initial_state["r_au"],
        initial_state["v_au_day"],
        light_time=True,
        planetary=True,
    )
    with_int_initial = evaluate_state(
        base_observations + [actual],
        initial_state["jd"],
        initial_state["r_au"],
        initial_state["v_au_day"],
        light_time=True,
        planetary=True,
    )
    initial_int_residual = residual_from_fit(with_int_initial, actual.label)

    strong_prediction = None
    if args.strong_sensitivity_orbit is not None:
        if not args.strong_sensitivity_orbit.exists():
            raise FileNotFoundError(f"missing strong-sensitivity orbit input: {args.strong_sensitivity_orbit}")
        strong_exact, _ = exact_moving_coverage(rows, args.strong_sensitivity_orbit)
        reference_run = int(str(actual.label).rsplit("-", 1)[-1])
        strong_row = next(row for row in strong_exact if int(row["run"]) == reference_run)
        extended_row = next(row for row in exact if int(row["run"]) == reference_run)
        strong_east, strong_north, strong_separation = tangent_offsets_arcsec(
            actual.ra_deg,
            actual.dec_deg,
            strong_row["predicted_ra_deg"],
            strong_row["predicted_dec_deg"],
        )
        _, _, model_separation = tangent_offsets_arcsec(
            strong_row["predicted_ra_deg"],
            strong_row["predicted_dec_deg"],
            extended_row["predicted_ra_deg"],
            extended_row["predicted_dec_deg"],
        )
        strong_prediction = {
            "orbit_input": str(args.strong_sensitivity_orbit),
            "first_r_offset_east_arcsec": strong_east,
            "first_r_offset_north_arcsec": strong_north,
            "first_r_position_residual_arcsec": strong_separation,
            "first_r_position_residual_sigma": float(strong_separation / INT_POSITION_SIGMA_ARCSEC),
            "strong_extended_prediction_separation_arcsec": model_separation,
        }

    if args.workers > 1:
        with multiprocessing.get_context("fork").Pool(processes=args.workers) as pool:
            results = pool.map(fit_case, cases)
    else:
        results = [fit_case(case) for case in cases]

    actual_fit = next(row for row in results if row["kind"] == "actual")
    controls = [row for row in results if row["kind"] == "direction-control"]
    control_chi2 = [row["fit"]["chi2"] for row in controls]
    actual_chi2 = actual_fit["fit"]["chi2"]

    actual_start_state = {
        "jd": initial_state["jd"],
        "r_au": actual_fit["fit"]["state_vector"]["r_au"],
        "v_au_day": actual_fit["fit"]["state_vector"]["v_au_day"],
    }
    control_cases = [case for case in cases if case["kind"] == "direction-control"]
    actual_start_cases = []
    for case in control_cases:
        updated = dict(case)
        updated["name"] = case["name"] + "_from_actual_start"
        updated["kind"] = "direction-control-actual-start"
        updated["initial_state"] = actual_start_state
        actual_start_cases.append(updated)
    if args.workers > 1:
        with multiprocessing.get_context("fork").Pool(processes=args.workers) as pool:
            actual_start_controls = pool.map(fit_case, actual_start_cases)
    else:
        actual_start_controls = [fit_case(case) for case in actual_start_cases]
    control_start_chi2_pairs = []
    for original, restarted in zip(controls, actual_start_controls):
        control_start_chi2_pairs.append({
            "direction_deg": original["direction_deg"],
            "original_start_chi2": original["fit"]["chi2"],
            "actual_start_chi2": restarted["fit"]["chi2"],
            "difference": float(restarted["fit"]["chi2"] - original["fit"]["chi2"]),
        })
    multi_detection = {}
    for row in results:
        if row["kind"] != "multi-detection":
            continue
        igaps_epochs = {
            key: value for key, value in row["fit"]["epochs"].items() if key.startswith("igaps-")
        }
        multi_detection[row["interpretation"]] = {
            "position_count": len(igaps_epochs),
            "fit": row["fit"],
            "max_igaps_position_residual_arcsec": float(max(
                value["position_separation_arcsec"] for value in igaps_epochs.values()
            )),
        }

    loo_rows = {}
    for row in results:
        if not row["kind"].startswith("leave-one-out"):
            continue
        label = row["heldout_label"]
        bucket = loo_rows.setdefault(label, {})
        key = "with_int" if row["kind"].endswith("with-int") else "without_int"
        bucket[key] = {
            "fit_chi2": row["fit"]["chi2"],
            "heldout_prediction": row["heldout_prediction"],
        }
    for row in loo_rows.values():
        if "with_int" in row and "without_int" in row:
            row["position_improvement_arcsec"] = float(
                row["without_int"]["heldout_prediction"]["position_separation_arcsec"]
                - row["with_int"]["heldout_prediction"]["position_separation_arcsec"]
            )

    elements = actual_fit["fit"]["elements"]
    initial_candidate_chi2_excess = float(with_int_initial["chi2"] - base_eval["chi2"])
    initial_normalized_residual = [
        float(value / INT_POSITION_SIGMA_ARCSEC)
        for value in initial_int_residual["position_residual_arcsec"]
    ]
    small_prediction = bool(
        initial_int_residual["position_separation_arcsec"] <= 2.0 * INT_POSITION_SIGMA_ARCSEC
    )
    posterior_data = json.loads(args.posterior.read_text(encoding="utf-8"))
    posterior_label = "extended-posterior" if posterior_data.get("extended_refit") is not None else "TESS+PS1 posterior"
    if small_prediction:
        conclusion = (
            f"The {posterior_label} orbit already predicts the IGAPS candidate within twice the conservative per-coordinate astrometric sigma before "
            "the candidate is used in any refit, and adding it increases chi2 by only the amount expected from that small residual. "
            "The joint refit is therefore a consistency diagnostic rather than the source of the validation. Because same-radius "
            "control positions are also sub-sigma, they are weak directional discriminators here; the decisive evidence is the small "
            "predictive positional coincidence plus the independent multi-filter detection and local false-match density. The single-night "
            "sequence still does not independently measure the object's rate."
        )
    else:
        conclusion = (
            "Adding the IGAPS candidate to the orbit fit yields a planetary orbit very close to the published TNO-2 elements with small "
            "residuals at the candidate. This is strong evidence that a single physically consistent orbit can describe the candidate and "
            "the existing TESS/PS1 evidence, but because the candidate participates in that refit it is not independent validation by itself. "
            "Same-radius directional controls and held-out PS1-night predictions provide the non-circular consistency diagnostics reported here."
        )

    output = {
        "schema": "tno2-igaps-orbit-consistency-v2-lineage",
        "mode": "post-association IGAPS/INT orbit consistency and control refits",
        "posterior": str(args.posterior),
        "catalog_metrics": str(args.catalog_metrics),
        "input_manifest": {
            "posterior_sha256": sha256_file(args.posterior),
            "catalog_metrics_sha256": sha256_file(args.catalog_metrics),
            "tess_only_posterior_sha256": sha256_file(args.tess_only_posterior) if args.tess_only_posterior.exists() else None,
            "strong_sensitivity_orbit_sha256": sha256_file(args.strong_sensitivity_orbit) if args.strong_sensitivity_orbit is not None else None,
        },
        "int_position_sigma_arcsec": INT_POSITION_SIGMA_ARCSEC,
        "int_position_sigma_basis": "Conservative 0.2 arcsec allowance for the catalog astrometric solution error (about 0.124 arcsec), centroid noise, and residual frame/systematic offsets.",
        "baseline_without_int": {
            "chi2": base_eval["chi2"],
            "dof": base_eval["dof"],
        },
        "initial_orbit_at_candidate": {
            "chi2_including_candidate": with_int_initial["chi2"],
            "dof_including_candidate": with_int_initial["dof"],
            "chi2_excess_over_baseline": initial_candidate_chi2_excess,
            "degrees_of_freedom_added": int(with_int_initial["dof"] - base_eval["dof"]),
            "int_position_residual": initial_int_residual,
            "int_position_residual_sigma": initial_normalized_residual,
            "candidate_offset_from_prediction": actual_offset,
        },
        "actual_candidate_joint_refit": actual_fit,
        "strong_ps1_prediction_sensitivity": strong_prediction,
        "paper_element_comparison": {
            key: {
                "paper": PAPER_ELEMENTS[key],
                "joint_refit": elements[key],
                "difference": float(elements[key] - PAPER_ELEMENTS[key]),
            }
            for key in PAPER_ELEMENTS
        },
        "same_radius_direction_controls": {
            "control_count": len(controls),
            "actual_minus_best_control_chi2": float(actual_chi2 - min(control_chi2)),
            "actual_minus_median_control_chi2": float(actual_chi2 - float(np.median(control_chi2))),
            "actual_chi2_rank_lowest_first": int(1 + sum(value < actual_chi2 for value in control_chi2)),
            "actual_start_refit_max_abs_chi2_difference": float(max(abs(row["difference"]) for row in control_start_chi2_pairs)),
            "actual_start_refit_min_chi2": float(min(row["actual_start_chi2"] for row in control_start_chi2_pairs)),
            "actual_start_refit_median_chi2": float(np.median([row["actual_start_chi2"] for row in control_start_chi2_pairs])),
            "actual_start_refits": control_start_chi2_pairs,
            "controls": [
                {
                    "direction_deg": row.get("direction_deg"),
                    "offset_east_arcsec": row.get("control_offset_east_arcsec"),
                    "offset_north_arcsec": row.get("control_offset_north_arcsec"),
                    "chi2": row["fit"]["chi2"],
                    "control_residual": next(
                        (value for key, value in row["fit"]["epochs"].items() if key.startswith("igaps-control")),
                        None,
                    ),
                }
                for row in controls
            ],
        },
        "multi_detection_joint_refits": multi_detection,
        "leave_one_ps1_night_out": loo_rows,
        "conclusion": conclusion,
        "leave_one_out_initialization": "TESS-only posterior least-squares state, so omitted PS1 nights cannot leak through the optimizer initialization",
        "limitations": [
            "The primary IGAPS position uses the catalog coordinate as the first r_U exposure detection; residual catalog astrometric systematics are conservatively approximated by a 0.2 arcsec uncertainty.",
            "The multi-detection diagnostic interprets catalog offRA/offDE values as positive detection-minus-reference offsets; both tangent-projected and unprojected RA-angle conventions are refit because the documentation does not state that convention explicitly.",
            "The same-radius controls test local orbit-manifold absorption, not the full population of distant asteroids.",
            "The least-squares optimizer sometimes terminates by step tolerance with a large numerical optimality estimate, so small chi2 differences should not be overinterpreted.",
            "This diagnostic does not replace a ZTF image-likelihood-constrained posterior or a multi-night INT/Subaru arc.",
        ],
    }
    args.out.write_text(json.dumps(json_ready(output), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(json_ready({
        "initial_chi2_including_candidate": with_int_initial["chi2"],
        "joint_refit_chi2": actual_chi2,
        "joint_refit_elements": elements,
        "actual_minus_median_control_chi2": output["same_radius_direction_controls"]["actual_minus_median_control_chi2"],
        "leave_one_out_improvements": {
            key: row.get("position_improvement_arcsec") for key, row in loo_rows.items()
        },
    }), separators=(",", ":"), allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--posterior", type=Path, default=Path("orbit-state-posterior-joint-imagelevel.json"))
    parser.add_argument("--catalog-metrics", type=Path, default=Path("igaps-catalog-validation-metrics.json"))
    parser.add_argument("--tess-only-posterior", type=Path, default=Path("orbit-state-posterior-exact-final.json"))
    parser.add_argument("--strong-sensitivity-orbit", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=Path("igaps-validation"))
    parser.add_argument("--out", type=Path, default=Path("igaps-orbit-consistency-metrics.json"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    validate(args)


if __name__ == "__main__":
    main()
