"""Fit the Lambert/two-body chain to quadratic-refined TESS candidate measurements."""
import argparse
import json
from dataclasses import replace
from pathlib import Path

from orbit_fit import json_ready, scan_lambert_chain
from tess_ephemeris import TessEphemeris


def load_refined_observation(label, blind_metrics_path, refined_path):
    from orbit_fit import SkyObservation

    blind = json.loads(Path(blind_metrics_path).read_text(encoding="utf-8"))
    refined_data = json.loads(Path(refined_path).read_text(encoding="utf-8"))
    sky = refined_data["sky"]
    return SkyObservation(
        label=label,
        jd=float(blind["reference_epoch_btjd"]) + 2457000.0,
        ra_deg=sky["ra_deg"],
        dec_deg=sky["dec_deg"],
        dra_deg_day=sky["dra_deg_day"],
        ddec_deg_day=sky["ddec_deg_day"],
        rate_half_step_day=refined_data.get("rate_half_step_day"),
    )


def load_refined_observations(epoch_args, use_tess_ephemeris=True):
    observations = [
        load_refined_observation(label, blind_metrics, refined)
        for label, blind_metrics, refined in epoch_args
    ]
    if not use_tess_ephemeris:
        return observations
    ephemeris = TessEphemeris.load_windows([
        (
            observation.jd - float(observation.rate_half_step_day or 2.0) - 0.25,
            observation.jd + float(observation.rate_half_step_day or 2.0) + 0.25,
        )
        for observation in observations
    ])
    with_observer = []
    for observation in observations:
        position, velocity = ephemeris.state_ecliptic(observation.jd)
        fields = {
            "observer_position_ecliptic_au": tuple(float(x) for x in position),
            "observer_velocity_ecliptic_au_day": tuple(float(x) for x in velocity),
        }
        if observation.rate_half_step_day is not None:
            half = float(observation.rate_half_step_day)
            minus_position, minus_velocity = ephemeris.state_ecliptic(observation.jd - half)
            plus_position, plus_velocity = ephemeris.state_ecliptic(observation.jd + half)
            fields.update({
                "observer_rate_minus_position_ecliptic_au": tuple(float(x) for x in minus_position),
                "observer_rate_minus_velocity_ecliptic_au_day": tuple(float(x) for x in minus_velocity),
                "observer_rate_plus_position_ecliptic_au": tuple(float(x) for x in plus_position),
                "observer_rate_plus_velocity_ecliptic_au_day": tuple(float(x) for x in plus_velocity),
            })
        with_observer.append(replace(observation, **fields))
    return with_observer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epoch", nargs=3, action="append", required=True,
                        metavar=("LABEL", "BLIND_METRICS", "CURVE_REFINED_JSON"))
    parser.add_argument("--out", type=Path, default=Path("orbit-refined-metrics.json"))
    parser.add_argument("--distance-min", type=float, default=25.0)
    parser.add_argument("--distance-max", type=float, default=100.0)
    parser.add_argument("--distance-step", type=float, default=5.0)
    parser.add_argument("--position-sigma-arcsec", type=float, default=8.0)
    parser.add_argument("--rate-sigma-deg-day", type=float, default=5e-4)
    parser.add_argument("--no-light-time", action="store_true")
    args = parser.parse_args()

    observations = load_refined_observations(args.epoch)
    result = scan_lambert_chain(
        observations,
        distance_min=args.distance_min,
        distance_max=args.distance_max,
        distance_step=args.distance_step,
        position_sigma_arcsec=args.position_sigma_arcsec,
        rate_sigma_deg_day=args.rate_sigma_deg_day,
        light_time=not args.no_light_time,
    )
    result["input_observations"] = [observation.__dict__ for observation in observations]
    args.out.write_text(json.dumps(json_ready(result), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    best = result["best"]
    print(json.dumps(json_ready({
        "rho1": best["rho1_au"],
        "rho2": best["rho2_au"],
        "chi2": best["chi2"],
        "physical": best["physical"],
        "elements": best["elements"],
    }), separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
