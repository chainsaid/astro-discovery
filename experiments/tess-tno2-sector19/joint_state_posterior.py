"""Planetary Cartesian posterior for the joint TESS+ground-arc observation set."""
import argparse
import json
from pathlib import Path

import numpy as np

from orbit_fit import SkyObservation, json_ready
from orbit_state_posterior import run_state_posterior


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation", type=Path, default=Path("ps1-validation-exact-metrics.json"))
    parser.add_argument("--out", type=Path, default=Path("orbit-state-posterior-joint-exact-final.json"))
    parser.add_argument("--walkers", type=int, default=18)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--burn", type=int, default=150)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--position-half-width-au", type=float, default=0.03)
    parser.add_argument("--velocity-half-width-au-day", type=float, default=2e-5)
    parser.add_argument("--initial-position-scale-au", type=float, default=2e-5)
    parser.add_argument("--initial-velocity-scale-au-day", type=float, default=2e-8)
    parser.add_argument("--initial-covariance-json", type=Path, default=None)
    args = parser.parse_args()

    validation = json.loads(args.validation.read_text(encoding="utf-8"))
    observations = [SkyObservation(**row) for row in validation["input_observations"]]
    initial_state = validation["final_planetary_state_fit"]["initial_state_ecliptic"]
    center_state = np.concatenate([initial_state["r_au"], initial_state["v_au_day"]]).astype(float)
    initial_covariance = None
    if args.initial_covariance_json is not None:
        initial_covariance = np.array(
            json.loads(args.initial_covariance_json.read_text(encoding="utf-8"))["covariance"],
            dtype=float,
        )
    posterior = run_state_posterior(
        observations,
        initial_state,
        center_state,
        position_sigma_arcsec=10.5,
        walkers=args.walkers,
        steps=args.steps,
        burn=args.burn,
        seed=args.seed,
        workers=args.workers,
        position_half_width_au=args.position_half_width_au,
        velocity_half_width_au_day=args.velocity_half_width_au_day,
        initial_position_scale_au=args.initial_position_scale_au,
        initial_velocity_scale_au_day=args.initial_velocity_scale_au_day,
        initial_covariance=initial_covariance,
    )
    posterior["model"] = (
        "planetary-perturbed Cartesian-state posterior; retarded light time; "
        "TESS spacecraft and observatory topocentric observer states; "
        "joint TESS+Pan-STARRS astrometric position/mean-motion likelihood"
    )
    result = {
        "mode": "joint TESS+Pan-STARRS planetary Cartesian posterior",
        "source_validation": str(args.validation),
        "planetary_state_least_squares": validation["final_planetary_state_fit"],
        "planetary_state_posterior": posterior,
        "input_observations": validation["input_observations"],
    }
    args.out.write_text(json.dumps(json_ready(result), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(json_ready({
        "posterior_elements": posterior["orbital_element_summary"],
        "acceptance_fraction_mean": posterior["acceptance_fraction_mean"],
        "sample_count": posterior["sample_count"],
        "runtime_seconds": posterior["runtime_seconds"],
    }), separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
