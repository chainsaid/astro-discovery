"""Post-designation orbit diagnostic using individual MPEC ground astrometry."""
import argparse
import json
import multiprocessing
from pathlib import Path

from astropy.time import Time

from igaps_archive_probe import INT_COORDINATES
from mpec_crosscheck import fetch_mpec, parse_observations
from orbit_fit import SkyObservation, json_ready, topocentric_observer_state_ecliptic
from orbit_state_fit import fit_state_orbit
from ps1_extended_orbit_refit import sky_observation_from_json
from ps1_validate import haleakala_observer_fields

PAPER_AU = 62.645
MPEC_AU = 63.2191819


def int_observer_fields(jd):
    position, velocity = topocentric_observer_state_ecliptic(jd, *INT_COORDINATES)
    return {
        "observer_position_ecliptic_au": tuple(float(x) for x in position),
        "observer_velocity_ecliptic_au_day": tuple(float(x) for x in velocity),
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
    fit, _ = fit_state_orbit(observations, initial_state, light_time=True, planetary=True, max_nfev=max_nfev)
    return {
        "name": name,
        "observation_count": len(observations),
        "chi2": fit["chi2"],
        "dof": fit["dof"],
        "optimizer_success": bool(fit["optimizer"]["success"]),
        "elements": fit["elements"],
    }


def run(args):
    ps1_metrics = json.loads(args.ps1_metrics.read_text(encoding="utf-8"))
    refit_metrics = json.loads(args.refit_metrics.read_text(encoding="utf-8"))
    tess = [sky_observation_from_json(row) for row in ps1_metrics["input_observations"] if row["label"] in {"s19", "s59", "s73"}]
    ground = mpec_ground_observations(args.mpec_cache_dir, args.position_sigma_arcsec)
    ps1_ground = [row for row in ground if row.label.startswith("mpec-F51")]
    int_ground = [row for row in ground if row.label.startswith("mpec-950")]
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
        ("tess_plus_mpec_int_ground", sorted([*tess, *int_ground], key=lambda row: row.jd)),
    ]
    payloads = [(name, rows, initial, args.max_nfev) for name, rows in variants]
    with multiprocessing.Pool(processes=min(len(payloads), args.workers)) as pool:
        rows_out = pool.map(fit_payload, payloads)
    for row in rows_out:
        a = row["elements"]["semimajor_axis_au"]
        row["official_semimajor_axis_difference_au"] = float(a - MPEC_AU)
        row["paper_semimajor_axis_difference_au"] = float(a - PAPER_AU)
    output = {
        "mode": "post-designation MPEC orbit-systematics diagnostic; not independent validation evidence",
        "position_sigma_arcsec_equal_weight": float(args.position_sigma_arcsec),
        "initial_state_source": "extended residual-selected scan fit",
        "variants": rows_out,
        "limitations": [
            "MPEC astrometry is post-discovery truth and cannot lower the blind false-alarm probability.",
            "Individual MPEC rows have no published uncertainties here, so equal weights are a diagnostic rather than the official MPC weighting scheme.",
            "Spacecraft C57 rows are excluded because MPC satellite offsets require separate handling.",
        ],
    }
    args.out.write_text(json.dumps(json_ready(output), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(json_ready({row["name"]: {
        "a_au": row["elements"]["semimajor_axis_au"],
        "official_a_difference_au": row["official_semimajor_axis_difference_au"],
        "paper_a_difference_au": row["paper_semimajor_axis_difference_au"],
        "chi2": row["chi2"],
        "dof": row["dof"],
    } for row in rows_out}), separators=(",", ":"), allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ps1-metrics", type=Path, default=Path("ps1-validation-imagelevel-metrics.json"))
    parser.add_argument("--refit-metrics", type=Path, default=Path("ps1-extended-orbit-refit-metrics.json"))
    parser.add_argument("--mpec-cache-dir", type=Path, default=Path("igaps-validation"))
    parser.add_argument("--position-sigma-arcsec", type=float, default=0.2)
    parser.add_argument("--max-nfev", type=int, default=240)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--out", type=Path, default=Path("mpec-orbit-diagnostic-metrics.json"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
