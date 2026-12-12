"""Cross-check compressed PS1 track astrometry with detection-level orbit fits.

The archival scan stores the individual Pan-STARRS detections that make up each
accepted within-night track, while the production orbit fit compresses each night
into one position/rate observation.  This script rebuilds those detections as
position-only observations using the catalog astrometric errors preserved in the
TAP cache, refits the same planetary Cartesian state, and tests sensitivity to
error scaling and whole-night omission.  It is a validation cross-check, not a
replacement for the production posterior.
"""
import argparse
import json
import multiprocessing
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from astropy.time import Time

from orbit_fit import SkyObservation, json_ready
from orbit_state_fit import evaluate_state, fit_state_orbit
from ps1_extended_orbit_refit import sky_observation_from_json
from ps1_extended_validation import parse_tap_detections
from ps1_validate import haleakala_observer_fields, jd_from_mjd_tai

OBSERVATION_DATE_RE = re.compile(r"20\d\d-\d\d-\d\d")


def observation_date(track):
    return Time(float(track["center_mjd"]), format="mjd").iso[:10]


def ps1_input_dates(refit_metrics):
    dates = set()
    for row in refit_metrics["input_observations"]:
        if row["label"].startswith("ps1-"):
            dates.update(OBSERVATION_DATE_RE.findall(row["label"]))
    return dates


def target_tracks(scan_metrics, refit_metrics, residual_limit_arcsec=20.0):
    dates = ps1_input_dates(refit_metrics)
    selected = {}
    for result in scan_metrics["accepted_tracks"]:
        track = result["track"]
        date = observation_date(track)
        if date not in dates or float(result["residual_arcsec"]) >= float(residual_limit_arcsec):
            continue
        if date in selected:
            raise ValueError(f"duplicate target PS1 track for {date}")
        selected[date] = result
    missing = sorted(dates - set(selected))
    if missing:
        raise ValueError(f"missing target PS1 tracks for {missing}")
    return [(date, selected[date]) for date in sorted(selected)]


def load_detection_index(cache_dir):
    rows = {}
    for path in sorted(Path(cache_dir).glob("ps1-tap-*.csv")):
        for row in parse_tap_detections(path.read_text(encoding="utf-8")):
            rows.setdefault(str(row["detectID"]), row)
    return rows


def detection_position_sigma(detection_row, error_scale=1.0, error_floor_arcsec=0.0):
    if float(error_scale) <= 0.0:
        raise ValueError("error scale must be positive")
    if float(error_floor_arcsec) < 0.0:
        raise ValueError("error floor must be nonnegative")
    catalog_errors = np.array([float(detection_row["ra_err"]), float(detection_row["dec_err"])], dtype=float)
    if not np.all(np.isfinite(catalog_errors)) or np.any(catalog_errors <= 0.0):
        raise ValueError("catalog positional error must be finite and positive")
    catalog_sigma = float(np.max(catalog_errors))
    return float(np.hypot(float(error_scale) * catalog_sigma, float(error_floor_arcsec)))


def detection_observation(date, detection, detection_row, error_scale=1.0, error_floor_arcsec=0.0):
    jd = float(detection_row.get("jd") or jd_from_mjd_tai(detection["mjd"]))
    return SkyObservation(
        f"ps1det-{date}-{detection['detectID']}",
        jd,
        float(detection["ra"]),
        float(detection["dec"]),
        0.0,
        0.0,
        position_sigma_arcsec=detection_position_sigma(detection_row, error_scale, error_floor_arcsec),
        measure_rate=False,
        **haleakala_observer_fields(jd),
    )


def build_detection_inputs(tracks, detection_index, refit_metrics, error_scale=1.0, error_floor_arcsec=0.0):
    observations = [
        sky_observation_from_json(row)
        for row in refit_metrics["input_observations"]
        if not row["label"].startswith("ps1-")
    ]
    detection_rows = []
    missing = []
    for date, result in tracks:
        for detection in result["track"]["detections"]:
            row = detection_index.get(str(detection["detectID"]))
            if row is None:
                missing.append(str(detection["detectID"]))
                continue
            if abs(float(row["ra"]) - float(detection["ra"])) > 1e-7 or abs(float(row["dec"]) - float(detection["dec"])) > 1e-7:
                raise ValueError(f"cached catalog row does not match serialized detection {detection['detectID']}")
            observations.append(detection_observation(
                date,
                detection,
                row,
                error_scale=error_scale,
                error_floor_arcsec=error_floor_arcsec,
            ))
            detection_rows.append({
                "date": date,
                "detectID": str(detection["detectID"]),
                "jd": float(row["jd"]),
                "ra_deg": float(detection["ra"]),
                "dec_deg": float(detection["dec"]),
                "position_sigma_arcsec": detection_position_sigma(row, error_scale, error_floor_arcsec),
                "catalog_ra_err_arcsec": float(row["ra_err"]),
                "catalog_dec_err_arcsec": float(row["dec_err"]),
                "filter": int(row["filter"]),
                "qf": float(row["qf"]),
                "psf_chi_sq": float(row["chi_sq"]),
            })
    if missing:
        raise ValueError(f"missing cached catalog errors for detectIDs {missing}")
    return sorted(observations, key=lambda row: row.jd), detection_rows


def compressed_ps1_observations(refit_metrics):
    return [
        sky_observation_from_json(row)
        for row in refit_metrics["input_observations"]
        if row["label"].startswith("ps1-")
    ]


def compressed_observation_date(observation):
    match = OBSERVATION_DATE_RE.search(observation.label)
    return match.group(0) if match else None


def detection_label_date(label):
    match = re.search(r"ps1det-(20\d\d-\d\d-\d\d)-", label)
    return match.group(1) if match else None


def summarize_fit(fit, observations=None):
    detection_rows = [row for row in fit["epochs"] if row["label"].startswith("ps1det-")]
    totals = [float(np.hypot(*row["position_residual_arcsec"])) for row in detection_rows]
    sigmas = {}
    if observations is not None:
        sigmas = {
            row.label: float(row.position_sigma_arcsec)
            for row in observations
            if row.label.startswith("ps1det-") and row.position_sigma_arcsec is not None
        }
    detection_chi2 = 0.0
    for row in detection_rows:
        sigma = sigmas.get(row["label"])
        if sigma is not None:
            east, north = row["position_residual_arcsec"]
            detection_chi2 += float((east / sigma)**2 + (north / sigma)**2)
    by_date = defaultdict(list)
    for row, total in zip(detection_rows, totals):
        by_date[detection_label_date(row["label"])].append(total)
    return {
        "chi2": fit["chi2"],
        "dof": fit["dof"],
        "elements": fit["elements"],
        "state_vector": fit["state_vector"],
        "optimizer_success": bool(fit["optimizer"]["success"]),
        "optimizer_message": fit["optimizer"]["message"],
        "optimizer_evaluations": fit["optimizer"]["evaluations"],
        "detection_residual_count": len(totals),
        "detection_chi2": detection_chi2,
        "non_detection_chi2": float(fit["chi2"] - detection_chi2),
        "detection_measurement_count": 2 * len(totals),
        "detection_residual_rms_arcsec": float(np.sqrt(np.mean(np.square(totals)))) if totals else None,
        "detection_residual_median_arcsec": float(np.median(totals)) if totals else None,
        "detection_residual_max_arcsec": max(totals, default=None),
        "date_residual_max_arcsec": {
            date: max(values) for date, values in sorted(by_date.items())
        },
    }


def compare_elements(fit, reference_fit):
    elements = fit["elements"]
    reference = reference_fit["elements"]
    keys = ("semimajor_axis_au", "eccentricity", "inclination_deg", "perihelion_au")
    return {
        key: float(elements[key] - reference[key]) for key in keys
    }


def initial_state_from_vector(state_jd, vector):
    return {
        "jd": float(state_jd),
        "r_au": [float(x) for x in vector[:3]],
        "v_au_day": [float(x) for x in vector[3:]],
    }


def state_vector(initial_state):
    return np.concatenate([initial_state["r_au"], initial_state["v_au_day"]]).astype(float)


def multistart_initial_states(initial_state, covariance, count, scale=1.0, seed=24):
    base = state_vector(initial_state)
    covariance = np.asarray(covariance, dtype=float)
    if covariance.shape != (6, 6):
        raise ValueError("multistart covariance must be a 6x6 matrix")
    rng = np.random.default_rng(int(seed))
    offsets = rng.multivariate_normal(np.zeros(6), covariance, size=int(count)) * float(scale)
    return [
        initial_state_from_vector(initial_state["jd"], base + offset)
        for offset in offsets
    ]


def fit_worker(payload):
    name, observations, initial_state, max_nfev, withheld, withheld_center = payload
    fit, _ = fit_state_orbit(
        observations,
        initial_state,
        light_time=True,
        planetary=True,
        max_nfev=max_nfev,
    )
    result = {
        "name": name,
        "start_state_vector": {
            "r_au": [float(x) for x in initial_state["r_au"]],
            "v_au_day": [float(x) for x in initial_state["v_au_day"]],
        },
        **summarize_fit(fit, observations),
    }
    if withheld:
        prediction = evaluate_state(
            withheld,
            fit["initial_state_ecliptic"]["jd"],
            fit["state_vector"]["r_au"],
            fit["state_vector"]["v_au_day"],
            light_time=True,
            planetary=True,
        )
        totals = [float(np.hypot(*row["position_residual_arcsec"])) for row in prediction["epochs"]]
        result["omitted_prediction_count"] = len(totals)
        result["omitted_prediction_max_arcsec"] = max(totals, default=None)
        result["omitted_prediction_rms_arcsec"] = float(np.sqrt(np.mean(np.square(totals)))) if totals else None
    if withheld_center:
        center_prediction = evaluate_state(
            withheld_center,
            fit["initial_state_ecliptic"]["jd"],
            fit["state_vector"]["r_au"],
            fit["state_vector"]["v_au_day"],
            light_time=True,
            planetary=True,
        )
        center_residual = center_prediction["epochs"][0]["position_residual_arcsec"]
        result["omitted_center_east_residual_arcsec"] = float(center_residual[0])
        result["omitted_center_north_residual_arcsec"] = float(center_residual[1])
        result["omitted_center_position_residual_arcsec"] = float(np.hypot(*center_residual))
    return result


def posterior_sigma68_mean(posterior_metrics, key):
    row = posterior_metrics["planetary_state_posterior"]["orbital_element_summary"][key]
    return float((row["sigma68_low"] + row["sigma68_high"]) / 2.0)


def crosscheck(args):
    scan_metrics = json.loads(args.scan_metrics.read_text(encoding="utf-8"))
    refit_metrics = json.loads(args.refit_metrics.read_text(encoding="utf-8"))
    posterior_metrics = json.loads(args.posterior.read_text(encoding="utf-8")) if args.posterior else None
    tracks = target_tracks(scan_metrics, refit_metrics, residual_limit_arcsec=args.residual_limit_arcsec)
    detection_index = load_detection_index(args.cache_dir)
    observations, detection_rows = build_detection_inputs(
        tracks,
        detection_index,
        refit_metrics,
        error_scale=1.0,
        error_floor_arcsec=args.error_floor_arcsec,
    )
    detection_observations = [row for row in observations if row.label.startswith("ps1det-")]
    compressed_observations = compressed_ps1_observations(refit_metrics)
    compressed_by_date = {
        compressed_observation_date(row): row for row in compressed_observations
    }
    initial_state = refit_metrics["fit"]["initial_state_ecliptic"]

    primary_fit, _ = fit_state_orbit(
        observations,
        initial_state,
        light_time=True,
        planetary=True,
        max_nfev=args.max_nfev,
    )
    primary = summarize_fit(primary_fit, observations)
    compressed_check = evaluate_state(
        compressed_observations,
        primary_fit["initial_state_ecliptic"]["jd"],
        primary_fit["state_vector"]["r_au"],
        primary_fit["state_vector"]["v_au_day"],
        light_time=True,
        planetary=True,
    )
    compressed_totals = {
        OBSERVATION_DATE_RE.search(row["label"]).group(0): float(np.hypot(*row["position_residual_arcsec"]))
        for row in compressed_check["epochs"]
    }

    scale_payloads = []
    for scale in args.error_scales:
        scaled, _ = build_detection_inputs(
            tracks,
            detection_index,
            refit_metrics,
            error_scale=float(scale),
            error_floor_arcsec=args.error_floor_arcsec,
        )
        scale_payloads.append((f"error-scale-{scale:g}", scaled, initial_state, args.max_nfev, None, None))

    robustness_payloads = []
    if args.alternate_initial_metrics is not None:
        alternate_metrics = json.loads(args.alternate_initial_metrics.read_text(encoding="utf-8"))
        alternate_state = alternate_metrics["final_planetary_state_fit"]["initial_state_ecliptic"]
        robustness_payloads.append(("start-original-three-night", observations, alternate_state, args.max_nfev, None, None))
    if args.multistart_count:
        covariance_payload = json.loads(args.multistart_covariance.read_text(encoding="utf-8"))
        multistart_states = multistart_initial_states(
            initial_state,
            covariance_payload["covariance"],
            args.multistart_count,
            scale=args.multistart_scale,
            seed=args.multistart_seed,
        )
        for index, state in enumerate(multistart_states):
            robustness_payloads.append((f"start-covariance-{index:03d}", observations, state, args.max_nfev, None, None))

    loo_payloads = []
    for date, _ in tracks:
        withheld = [row for row in detection_observations if detection_label_date(row.label) == date]
        subset = [row for row in observations if detection_label_date(row.label) != date]
        center = compressed_by_date.get(date)
        withheld_center = [center] if center is not None else []
        loo_payloads.append((f"omit-{date}", subset, initial_state, args.leave_one_out_max_nfev, withheld, withheld_center))

    auxiliary_payloads = [*scale_payloads, *robustness_payloads, *loo_payloads]
    workers = min(args.workers, len(auxiliary_payloads))
    with multiprocessing.Pool(processes=workers) as pool:
        auxiliary = pool.map(fit_worker, auxiliary_payloads)
    scale_rows = [row for row in auxiliary if row["name"].startswith("error-scale-")]
    robustness_rows = [row for row in auxiliary if row["name"].startswith("start-")]
    loo_rows = [row for row in auxiliary if row["name"].startswith("omit-")]
    for row in scale_rows:
        row["error_scale"] = float(row["name"].removeprefix("error-scale-"))
    for row in loo_rows:
        row["omitted_date"] = row["name"].removeprefix("omit-")
    for row in robustness_rows:
        row["element_difference_from_primary_fit"] = {
            key: float(row["elements"][key] - primary_fit["elements"][key])
            for key in ("semimajor_axis_au", "eccentricity", "inclination_deg", "perihelion_au")
        }
        row["state_position_difference_from_primary_au"] = float(np.linalg.norm(
            np.asarray(row["state_vector"]["r_au"], dtype=float) - np.asarray(primary_fit["state_vector"]["r_au"], dtype=float)
        ))
        row["state_velocity_difference_from_primary_au_day"] = float(np.linalg.norm(
            np.asarray(row["state_vector"]["v_au_day"], dtype=float) - np.asarray(primary_fit["state_vector"]["v_au_day"], dtype=float)
        ))

    comparison = compare_elements(primary_fit, refit_metrics["fit"])
    posterior_comparison = None
    if posterior_metrics is not None:
        posterior_comparison = {
            key: {
                "difference": comparison[key],
                "posterior_sigma68_mean": posterior_sigma68_mean(posterior_metrics, key),
                "difference_within_sigma68": abs(comparison[key]) <= posterior_sigma68_mean(posterior_metrics, key),
            }
            for key in ("semimajor_axis_au", "eccentricity", "inclination_deg", "perihelion_au")
        }

    output = {
        "mode": "detection-level PS1 catalog-astrometry cross-check of the compressed-track orbit fit",
        "scan_metrics": str(args.scan_metrics),
        "refit_metrics": str(args.refit_metrics),
        "target_track_dates": [date for date, _ in tracks],
        "target_track_count": len(tracks),
        "detection_count": len(detection_rows),
        "non_ps1_observation_count": len(observations) - len(detection_observations),
        "catalog_error_arcsec": {
            "min": min(row["position_sigma_arcsec"] for row in detection_rows),
            "median": float(np.median([row["position_sigma_arcsec"] for row in detection_rows])),
            "max": max(row["position_sigma_arcsec"] for row in detection_rows),
        },
        "error_floor_arcsec": float(args.error_floor_arcsec),
        "naive_independent_noise_inflation_factor": float(np.sqrt(
            primary["detection_chi2"] / max(primary["detection_measurement_count"], 1)
        )),
        "detection_inputs": detection_rows,
        "primary_fit": primary,
        "compressed_track_position_check": {
            "count": len(compressed_totals),
            "rms_arcsec": float(np.sqrt(np.mean(np.square(list(compressed_totals.values()))))),
            "max_arcsec": max(compressed_totals.values(), default=None),
            "date_residual_arcsec": compressed_totals,
        },
        "compressed_reference_fit": {
            "chi2": refit_metrics["fit"]["chi2"],
            "dof": refit_metrics["fit"]["dof"],
            "elements": refit_metrics["fit"]["elements"],
            "state_vector": refit_metrics["fit"]["state_vector"],
        },
        "element_difference_from_compressed_fit": comparison,
        "posterior_sigma68_comparison": posterior_comparison,
        "error_scale_sensitivity": scale_rows,
        "initial_state_robustness": {
            "count": len(robustness_rows),
            "success_count": sum(row["optimizer_success"] for row in robustness_rows),
            "max_semimajor_axis_difference_from_primary_au": max(
                (abs(row["element_difference_from_primary_fit"]["semimajor_axis_au"]) for row in robustness_rows),
                default=None,
            ),
            "max_state_position_difference_from_primary_au": max(
                (row["state_position_difference_from_primary_au"] for row in robustness_rows),
                default=None,
            ),
            "rows": robustness_rows,
        },
        "leave_one_ps1_night_out": {
            "count": len(loo_rows),
            "success_count": sum(row["optimizer_success"] for row in loo_rows),
            "max_omitted_prediction_arcsec": max((row["omitted_prediction_max_arcsec"] for row in loo_rows), default=None),
            "max_omitted_center_prediction_arcsec": max((row["omitted_center_position_residual_arcsec"] for row in loo_rows), default=None),
            "rows": loo_rows,
        },
        "limitations": [
            "PS1 detections are catalog-level astrometry, not image-level pixel likelihoods.",
            "raErr/decErr capture catalog positional noise but not necessarily shared within-night or systematic covariance; the naive inflation factor ignores fitted-parameter degrees of freedom and error-scale sensitivity is a substitute, not a covariance model.",
            "This cross-check validates the compressed-track approximation but does not replace the production posterior.",
        ],
    }
    args.out.write_text(json.dumps(json_ready(output), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(json_ready({
        "detection_count": output["detection_count"],
        "chi2": primary["chi2"],
        "dof": primary["dof"],
        "a_difference_au": comparison["semimajor_axis_au"],
        "e_difference": comparison["eccentricity"],
        "i_difference_deg": comparison["inclination_deg"],
        "max_detection_residual_arcsec": primary["detection_residual_max_arcsec"],
        "loo_max_prediction_arcsec": output["leave_one_ps1_night_out"]["max_omitted_prediction_arcsec"],
        "loo_max_center_prediction_arcsec": output["leave_one_ps1_night_out"]["max_omitted_center_prediction_arcsec"],
    }), separators=(",", ":"), allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan-metrics", type=Path, default=Path("ps1-extended-validation-metrics.json"))
    parser.add_argument("--refit-metrics", type=Path, default=Path("ps1-extended-orbit-refit-metrics.json"))
    parser.add_argument("--posterior", type=Path, default=Path("orbit-state-posterior-joint-extendedps1-imagelevel.json"))
    parser.add_argument("--cache-dir", type=Path, default=Path("ps1-cache"))
    parser.add_argument("--out", type=Path, default=Path("ps1-detection-orbit-crosscheck-metrics.json"))
    parser.add_argument("--residual-limit-arcsec", type=float, default=20.0)
    parser.add_argument("--error-floor-arcsec", type=float, default=0.0)
    parser.add_argument("--error-scales", type=float, nargs="+", default=[0.5, 1.0, 1.3, 2.0])
    parser.add_argument("--max-nfev", type=int, default=250)
    parser.add_argument("--leave-one-out-max-nfev", type=int, default=180)
    parser.add_argument("--alternate-initial-metrics", type=Path, default=Path("ps1-validation-imagelevel-metrics.json"))
    parser.add_argument("--multistart-covariance", type=Path, default=Path("orbit-extendedps1-initial-covariance.json"))
    parser.add_argument("--multistart-count", type=int, default=8)
    parser.add_argument("--multistart-scale", type=float, default=1.0)
    parser.add_argument("--multistart-seed", type=int, default=24)
    parser.add_argument("--workers", type=int, default=8)
    crosscheck(parser.parse_args())


if __name__ == "__main__":
    main()
