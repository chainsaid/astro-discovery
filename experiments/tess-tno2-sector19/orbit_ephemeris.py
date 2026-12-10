"""Posterior orbit ephemerides for archival validation."""
import argparse
import json
from pathlib import Path

import numpy as np

from orbit_fit import (
    ECLIPTIC_TO_EQUATORIAL,
    dense_two_body_span,
    direction_light_time,
    earth_heliocentric_equatorial,
    evaluate_chain,
    json_ready,
    ra_dec,
)


def dense_from_state(state, jd_values, margin_days=2.0, planetary=False):
    reference_jd = float(state["jd"])
    # Observation times are reception times; emission is earlier by up to about
    # half a day at the distances of interest.  The margin covers that offset.
    offsets = np.array(jd_values, dtype=float) - reference_jd
    return dense_two_body_span(
        np.array(state["r_au"], dtype=float),
        np.array(state["v_au_day"], dtype=float),
        float(np.min(offsets) - margin_days),
        float(np.max(offsets) + margin_days),
        planetary=planetary,
        reference_jd=reference_jd,
    ), reference_jd


def direction_from_dense(dense, reference_jd, jd, light_time=True):
    if light_time:
        return direction_light_time(dense, reference_jd, jd)
    state = dense(float(jd) - float(reference_jd))
    object_eq = ECLIPTIC_TO_EQUATORIAL @ state[:3]
    earth_eq = np.array(earth_heliocentric_equatorial(float(jd)))
    geocentric = object_eq - earth_eq
    return geocentric / np.linalg.norm(geocentric), float(np.linalg.norm(geocentric))


def ephemeris_from_state(state, jd_values, light_time=True, planetary=False):
    dense, reference_jd = dense_from_state(state, jd_values, planetary=planetary)
    rows = []
    for jd in jd_values:
        direction, distance = direction_from_dense(dense, reference_jd, float(jd), light_time=light_time)
        ra, dec = ra_dec(direction)
        rows.append({
            "jd": float(jd),
            "ra_deg": float(ra),
            "dec_deg": float(dec),
            "geocentric_distance_au": float(distance),
        })
    return rows


def sample_state(observations, parameters, light_time=True):
    rho1, rho2, east1, north1, east2, north2 = parameters
    return evaluate_chain(
        observations,
        rho1,
        rho2,
        position_sigma_arcsec=8.0,
        rate_sigma_deg_day=5e-4,
        light_time=light_time,
        direction_offsets=[east1, north1, east2, north2],
    )["initial_state_ecliptic"]


def evenly_spaced_rows(rows, count):
    if count >= len(rows):
        return list(rows)
    indices = np.unique(np.linspace(0, len(rows) - 1, int(count)).round().astype(int))
    return [rows[int(index)] for index in indices]


def cartesian_posterior_states(data, sample_count=None):
    """Extract Cartesian-state posterior samples, or None for legacy Lambert files."""
    posterior = data.get("planetary_state_posterior")
    if posterior is None:
        return None
    reference_jd = float(posterior["best_state_vector"]["jd"])
    least_squares = data["planetary_state_least_squares"]
    states = [{
        "jd": reference_jd,
        "r_au": least_squares["state_vector"]["r_au"],
        "v_au_day": least_squares["state_vector"]["v_au_day"],
    }]
    rows = posterior.get("thinned_state_samples", [])
    if sample_count is not None:
        rows = evenly_spaced_rows(rows, sample_count)
    for sample in rows:
        states.append({
            "jd": reference_jd,
            "r_au": [float(x) for x in sample[:3]],
            "v_au_day": [float(x) for x in sample[3:]],
        })
    return states


def circular_mean_direction(rows):
    vectors = np.array([
        [np.cos(np.radians(row["dec_deg"])) * np.cos(np.radians(row["ra_deg"])),
         np.cos(np.radians(row["dec_deg"])) * np.sin(np.radians(row["ra_deg"])),
         np.sin(np.radians(row["dec_deg"]))]
        for row in rows
    ])
    direction = np.median(vectors, axis=0)
    direction /= np.linalg.norm(direction)
    return ra_dec(direction)


def summarize_posterior_ephemeris(sample_rows):
    output = []
    for index, jd in enumerate(sample_rows[0]):
        rows = [sample[index] for sample in sample_rows]
        ra, dec = circular_mean_direction(rows)
        separations = []
        for row in rows:
            dra = (row["ra_deg"] - ra + 180.0) % 360.0 - 180.0
            ddec = row["dec_deg"] - dec
            separations.append(np.hypot(dra * np.cos(np.radians(dec)), ddec) * 3600.0)
        output.append({
            "jd": float(jd["jd"]),
            "ra_deg": float(ra),
            "dec_deg": float(dec),
            "posterior_radius68_arcsec": float(np.percentile(separations, 68)),
            "posterior_radius95_arcsec": float(np.percentile(separations, 95)),
            "geocentric_distance_median_au": float(np.median([row["geocentric_distance_au"] for row in rows])),
        })
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--posterior", type=Path, default=Path("orbit-posterior-metrics.json"))
    parser.add_argument("--jd", type=float, action="append", default=None)
    parser.add_argument("--jd-min", type=float, default=None)
    parser.add_argument("--jd-max", type=float, default=None)
    parser.add_argument("--step-days", type=float, default=5.0)
    parser.add_argument("--posterior-samples", type=int, default=80)
    parser.add_argument("--out", type=Path, default=Path("orbit-ephemeris.json"))
    args = parser.parse_args()

    data = json.loads(Path(args.posterior).read_text(encoding="utf-8"))
    if args.jd:
        jd_values = sorted(float(x) for x in args.jd)
    elif args.jd_min is not None and args.jd_max is not None:
        jd_values = list(np.arange(args.jd_min, args.jd_max + 1e-9, args.step_days))
    else:
        raise ValueError("provide --jd or both --jd-min and --jd-max")

    cartesian_states = cartesian_posterior_states(data, args.posterior_samples)
    if cartesian_states is not None:
        light_time = bool(data["planetary_state_least_squares"].get("light_time", True))
        result = {
            "light_time": light_time,
            "planetary_perturbations": True,
            "least_squares_ephemeris": ephemeris_from_state(
                cartesian_states[0], jd_values, light_time=light_time, planetary=True
            ),
        }
        sample_rows = [
            ephemeris_from_state(state, jd_values, light_time=light_time, planetary=True)
            for state in cartesian_states[1:]
        ]
        if sample_rows:
            result["posterior_ephemeris"] = summarize_posterior_ephemeris(sample_rows)
            result["posterior_sample_count"] = len(sample_rows)
    else:
        light_time = bool(data["least_squares_fit"].get("light_time", True))
        best_state = data["least_squares_fit"]["initial_state_ecliptic"]
        result = {
            "light_time": light_time,
            "planetary_perturbations": False,
            "least_squares_ephemeris": ephemeris_from_state(best_state, jd_values, light_time=light_time),
        }
        observations_data = data.get("input_observations", [])
        all_samples = data.get("posterior", {}).get("thinned_parameter_samples", [])
        samples = evenly_spaced_rows(all_samples, args.posterior_samples)
        if observations_data and samples:
            # input_observations is already serialized; reconstruct the small dataclass
            # directly rather than rereading experiment products.
            from orbit_fit import SkyObservation
            observations = [SkyObservation(**row) for row in observations_data]
            sample_rows = []
            for parameters in samples:
                state = sample_state(observations, parameters, light_time=light_time)
                sample_rows.append(ephemeris_from_state(state, jd_values, light_time=light_time))
            result["posterior_ephemeris"] = summarize_posterior_ephemeris(sample_rows)
            result["posterior_sample_count"] = len(sample_rows)
    args.out.write_text(json.dumps(json_ready(result), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(json_ready(result.get("posterior_ephemeris", result["least_squares_ephemeris"])[:3]), separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
