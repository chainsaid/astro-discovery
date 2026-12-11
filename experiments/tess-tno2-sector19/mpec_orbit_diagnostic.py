"""Post-designation orbit diagnostic using individual MPEC ground astrometry."""
import argparse
import json
import multiprocessing
import dataclasses
from pathlib import Path

import numpy as np
from astropy.time import Time

from igaps_archive_probe import INT_COORDINATES
from mpec_crosscheck import fetch_mpec, parse_observation_line, parse_observations, plain_text
from orbit_fit import AU_KM, EQUATORIAL_TO_ECLIPTIC, MU_SUN, SkyObservation, dense_two_body_span, earth_state_ecliptic, json_ready, orbit_elements, topocentric_observer_state_ecliptic
from orbit_state_fit import evaluate_state, fit_state_orbit
from ps1_extended_orbit_refit import sky_observation_from_json
from ps1_validate import haleakala_observer_fields

PAPER_AU = 62.645
MPEC_AU = 63.2191819


def keplerian_state(semimajor_axis_au, eccentricity, inclination_deg, node_deg, perihelion_deg, mean_anomaly_deg):
    inc = np.radians(inclination_deg)
    node = np.radians(node_deg)
    peri = np.radians(perihelion_deg)
    mean_anomaly = np.radians(mean_anomaly_deg)
    eccentric_anomaly = mean_anomaly
    for _ in range(40):
        eccentric_anomaly -= (
            (eccentric_anomaly - eccentricity * np.sin(eccentric_anomaly) - mean_anomaly)
            / (1.0 - eccentricity * np.cos(eccentric_anomaly))
        )
    x = semimajor_axis_au * (np.cos(eccentric_anomaly) - eccentricity)
    y = semimajor_axis_au * np.sqrt(1.0 - eccentricity**2) * np.sin(eccentric_anomaly)
    mean_motion = np.sqrt(MU_SUN / semimajor_axis_au**3)
    denominator = 1.0 - eccentricity * np.cos(eccentric_anomaly)
    vx = -semimajor_axis_au * mean_motion * np.sin(eccentric_anomaly) / denominator
    vy = semimajor_axis_au * mean_motion * np.sqrt(1.0 - eccentricity**2) * np.cos(eccentric_anomaly) / denominator
    cp, sp = np.cos(peri), np.sin(peri)
    ci, si = np.cos(inc), np.sin(inc)
    cn, sn = np.cos(node), np.sin(node)
    rotation = np.array([
        [cn * cp - sn * sp * ci, -cn * sp - sn * cp * ci, sn * si],
        [sn * cp + cn * sp * ci, -sn * sp + cn * cp * ci, -cn * si],
        [sp * si, cp * si, ci],
    ])
    return rotation @ np.array([x, y, 0.0]), rotation @ np.array([vx, vy, 0.0])


def official_mpec_state():
    return keplerian_state(63.2191819, 0.4526575, 16.38455, 332.36813, 214.80169, 310.98687)


def station_residual_summary(result):
    grouped = {}
    for epoch in result["epochs"]:
        station = epoch["label"].split("-")[1] if epoch["label"].startswith("mpec-") else "other"
        residual = epoch["position_residual_arcsec"]
        grouped.setdefault(station, []).append(float(np.hypot(residual[0], residual[1])))
    return {
        station: {
            "count": len(values),
            "rms_position_residual_arcsec": float(np.sqrt(np.mean(np.array(values) ** 2))),
            "max_position_residual_arcsec": float(np.max(values)),
        }
        for station, values in sorted(grouped.items())
    }


def int_observer_fields(jd):
    position, velocity = topocentric_observer_state_ecliptic(jd, *INT_COORDINATES)
    return {
        "observer_position_ecliptic_au": tuple(float(x) for x in position),
        "observer_velocity_ecliptic_au_day": tuple(float(x) for x in velocity),
    }


def parse_signed_fixed_width(text):
    return float("".join(str(text).split()))


def parse_c57_spacecraft_rows(document):
    lines = plain_text(document).splitlines()
    rows = []
    for index, line in enumerate(lines):
        row = parse_observation_line(line)
        if row is None or row["station"] != "C57":
            continue
        offset_line = None
        for candidate in lines[index + 1:index + 4]:
            if len(candidate) < 70 or candidate[15:32] != line[15:32]:
                continue
            if candidate[12:15].strip() == "2s" and candidate[32] == "1":
                offset_line = candidate
                break
        if offset_line is None:
            continue
        try:
            offset_km = np.array([
                parse_signed_fixed_width(offset_line[34:45]),
                parse_signed_fixed_width(offset_line[46:57]),
                parse_signed_fixed_width(offset_line[58:69]),
            ], dtype=float)
        except ValueError:
            continue
        row["spacecraft_offset_equatorial_km"] = [float(x) for x in offset_km]
        rows.append(row)
    return rows


def spacecraft_observer_fields(jd, offset_equatorial_km):
    earth_position, earth_velocity = earth_state_ecliptic(jd)
    offset_ecliptic = EQUATORIAL_TO_ECLIPTIC @ (np.array(offset_equatorial_km, dtype=float) / AU_KM)
    return {
        "observer_position_ecliptic_au": tuple(float(x) for x in earth_position + offset_ecliptic),
        "observer_velocity_ecliptic_au_day": tuple(float(x) for x in earth_velocity),
    }


def mpec_ground_observations(cache_dir, position_sigma_arcsec):
    document, _ = fetch_mpec(cache_dir, cache_only=False)
    rows = [row for row in parse_observations(document) if row["station"] in {"F51", "950"}]
    observations = []
    for index, row in enumerate(rows):
        jd = float(Time(row["jd_utc"], format="jd", scale="utc").tdb.jd)
        fields = haleakala_observer_fields(jd) if row["station"] == "F51" else int_observer_fields(jd)
        observations.append(SkyObservation(
            f"mpec-{row['station']}-{index}",
            jd,
            float(row["ra_deg"]),
            float(row["dec_deg"]),
            0.0,
            0.0,
            position_sigma_arcsec=float(position_sigma_arcsec),
            measure_rate=False,
            **fields,
        ))
    return observations


def fit_payload(payload):
    name, observations, initial_state, max_nfev = payload
    fit, vector = fit_state_orbit(observations, initial_state, light_time=True, planetary=True, max_nfev=max_nfev)
    c57_squared = []
    ground_squared = []
    for epoch in fit["epochs"]:
        residual = epoch["position_residual_arcsec"]
        squared = float(residual[0] ** 2 + residual[1] ** 2)
        if epoch["label"].startswith("mpec-C57"):
            c57_squared.append(squared)
        elif epoch["label"].startswith("mpec-"):
            ground_squared.append(squared)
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
        "observation_count": len(observations),
        "chi2": fit["chi2"],
        "dof": fit["dof"],
        "optimizer_success": bool(fit["optimizer"]["success"]),
        "elements": fit["elements"],
        "elements_at_mpec_epoch": orbit_elements(common_state[:3], common_state[3:]),
        "common_epoch_jd": common_jd,
        "common_state_vector": {
            "r_au": [float(x) for x in common_state[:3]],
            "v_au_day": [float(x) for x in common_state[3:]],
        },
        "state_jd": state_jd,
        "state_vector": {"r_au": [float(x) for x in vector[:3]], "v_au_day": [float(x) for x in vector[3:]]},
        "c57_rms_position_residual_arcsec": float(np.sqrt(np.mean(c57_squared))) if c57_squared else None,
        "ground_rms_position_residual_arcsec": float(np.sqrt(np.mean(ground_squared))) if ground_squared else None,
    }


def run(args):
    ps1_metrics = json.loads(args.ps1_metrics.read_text(encoding="utf-8"))
    refit_metrics = json.loads(args.refit_metrics.read_text(encoding="utf-8"))
    tess = [sky_observation_from_json(row) for row in ps1_metrics["input_observations"] if row["label"] in {"s19", "s59", "s73"}]
    ground = mpec_ground_observations(args.mpec_cache_dir, args.position_sigma_arcsec)
    document, _ = fetch_mpec(args.mpec_cache_dir, cache_only=False)
    spacecraft = []
    for index, row in enumerate(parse_c57_spacecraft_rows(document)):
        jd = float(Time(row["jd_utc"], format="jd", scale="utc").tdb.jd)
        spacecraft.append(SkyObservation(
            f"mpec-C57-{index}",
            jd,
            float(row["ra_deg"]),
            float(row["dec_deg"]),
            0.0,
            0.0,
            position_sigma_arcsec=float(args.position_sigma_arcsec),
            measure_rate=False,
            **spacecraft_observer_fields(jd, row["spacecraft_offset_equatorial_km"]),
        ))
    ps1_ground = [row for row in ground if row.label.startswith("mpec-F51")]
    initial = {
        "jd": ps1_metrics["final_planetary_state_fit"]["initial_state_ecliptic"]["jd"],
        "r_au": refit_metrics["fit"]["state_vector"]["r_au"],
        "v_au_day": refit_metrics["fit"]["state_vector"]["v_au_day"],
    }
    variants = [
        ("mpec_ground_only", ground),
        ("mpec_ps1_ground_only", ps1_ground),
        ("tess_plus_mpec_ground", sorted([*tess, *ground], key=lambda row: row.jd)),
        ("tess_plus_mpec_ps1_ground", sorted([*tess, *ps1_ground], key=lambda row: row.jd)),
    ]
    for c57_sigma in args.c57_sigmas:
        weighted_spacecraft = [dataclasses.replace(row, position_sigma_arcsec=float(c57_sigma)) for row in spacecraft]
        variants.append((
            f"mpec_all_including_c57_sigma_{c57_sigma:g}",
            sorted([*ground, *weighted_spacecraft], key=lambda row: row.jd),
        ))
    official_r, official_v = official_mpec_state()
    realistic_spacecraft = [dataclasses.replace(row, position_sigma_arcsec=4.0) for row in spacecraft]
    all_mpec = sorted([*ground, *realistic_spacecraft], key=lambda row: row.jd)
    official_eval = evaluate_state(
        all_mpec,
        2461200.5,
        official_r,
        official_v,
        light_time=True,
        planetary=True,
    )
    reproduction_epoch_jd = float(initial["jd"])
    backward_dt = reproduction_epoch_jd - 2461200.5
    official_backward_dense = dense_two_body_span(
        official_r,
        official_v,
        backward_dt - 1.0,
        backward_dt + 1.0,
        planetary=True,
        reference_jd=2461200.5,
    )
    official_reproduction_epoch_state = official_backward_dense(backward_dt)
    official_reproduction_epoch_elements = orbit_elements(
        official_reproduction_epoch_state[:3], official_reproduction_epoch_state[3:]
    )
    official_initial = {"jd": 2461200.5, "r_au": official_r, "v_au_day": official_v}
    official_weighted_all = all_mpec
    payloads = [(name, rows, initial, args.max_nfev) for name, rows in variants]
    payloads.append(("mpec_all_including_c57_official_start", official_weighted_all, official_initial, args.max_nfev))
    with multiprocessing.Pool(processes=min(len(payloads), args.workers)) as pool:
        rows_out = pool.map(fit_payload, payloads)
    for row in rows_out:
        a = row["elements_at_mpec_epoch"]["semimajor_axis_au"]
        row["official_semimajor_axis_difference_at_mpec_epoch_au"] = float(a - MPEC_AU)
    official_start = next((row for row in rows_out if row["name"] == "mpec_all_including_c57_official_start"), None)
    if official_start is not None:
        reference_r = np.array(official_start["common_state_vector"]["r_au"], dtype=float)
        reference_v = np.array(official_start["common_state_vector"]["v_au_day"], dtype=float)
        for row in rows_out:
            row["position_difference_from_official_start_at_mpec_epoch_km"] = float(
                np.linalg.norm(np.array(row["common_state_vector"]["r_au"], dtype=float) - reference_r) * AU_KM
            )
            row["velocity_difference_from_official_start_at_mpec_epoch_au_day"] = float(
                np.linalg.norm(np.array(row["common_state_vector"]["v_au_day"], dtype=float) - reference_v)
            )
    exact_official_r, exact_official_v = official_mpec_state()
    for row in rows_out:
        row["position_difference_from_official_elements_at_mpec_epoch_km"] = float(
            np.linalg.norm(np.array(row["common_state_vector"]["r_au"], dtype=float) - exact_official_r) * AU_KM
        )
        row["velocity_difference_from_official_elements_at_mpec_epoch_au_day"] = float(
            np.linalg.norm(np.array(row["common_state_vector"]["v_au_day"], dtype=float) - exact_official_v)
        )
    output = {
        "mode": "post-designation MPEC orbit-systematics diagnostic; not independent validation evidence",
        "position_sigma_arcsec_equal_weight": float(args.position_sigma_arcsec),
        "initial_state_source": "extended residual-selected scan fit",
        "variants": rows_out,
        "official_state_direct_evaluation": {
            "epoch_jd_tt": 2461200.5,
            "station_residuals": station_residual_summary(official_eval),
            "chi2_equal_diagnostic_weights": official_eval["chi2"],
        },
        "official_state_propagated_to_reproduction_epoch": {
            "epoch_jd": reproduction_epoch_jd,
            "elements": official_reproduction_epoch_elements,
        },
        "epoch_comparison_note": "Elements labeled elements_at_mpec_epoch are osculating solar-only elements propagated to the MPEC epoch before comparison; comparing fits at their different native state epochs can create a spurious orbit-scale difference.",
        "limitations": [
            "MPEC astrometry is post-discovery truth and cannot lower the blind false-alarm probability.",
            "Individual MPEC rows have no published uncertainties here, so equal weights are a diagnostic rather than the official MPC weighting scheme.",
            "C57 spacecraft rows use the MPC type-1 geocenter-to-spacecraft vectors but still use equal diagnostic weights rather than official uncertainties.",
        ],
    }
    args.out.write_text(json.dumps(json_ready(output), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(json_ready({row["name"]: {
        "a_au": row["elements_at_mpec_epoch"]["semimajor_axis_au"],
        "official_a_difference_au": row["official_semimajor_axis_difference_at_mpec_epoch_au"],
        "chi2": row["chi2"],
        "dof": row["dof"],
        "c57_rms_position_residual_arcsec": row["c57_rms_position_residual_arcsec"],
        "ground_rms_position_residual_arcsec": row["ground_rms_position_residual_arcsec"],
        "position_difference_from_official_start_km": row.get("position_difference_from_official_start_at_mpec_epoch_km"),
    } for row in rows_out}), separators=(",", ":"), allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ps1-metrics", type=Path, default=Path("ps1-validation-imagelevel-metrics.json"))
    parser.add_argument("--refit-metrics", type=Path, default=Path("ps1-extended-orbit-refit-metrics.json"))
    parser.add_argument("--mpec-cache-dir", type=Path, default=Path("igaps-validation"))
    parser.add_argument("--position-sigma-arcsec", type=float, default=0.2)
    parser.add_argument("--c57-sigmas", type=float, nargs="+", default=[4.0])
    parser.add_argument("--max-nfev", type=int, default=240)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--out", type=Path, default=Path("mpec-orbit-diagnostic-metrics.json"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
