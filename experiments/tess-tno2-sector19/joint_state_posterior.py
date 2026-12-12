"""Planetary Cartesian posterior for the joint TESS+ground-arc observation set."""
import argparse
import json
from pathlib import Path

import numpy as np

from artifact_manifest import sha256_file

from orbit_fit import SkyObservation, json_ready
from orbit_state_posterior import run_state_posterior


def load_joint_inputs(validation_path, extended_refit_path=None):
    validation = json.loads(Path(validation_path).read_text(encoding="utf-8"))
    if extended_refit_path is not None:
        extended = json.loads(Path(extended_refit_path).read_text(encoding="utf-8"))
        observations = [SkyObservation(**row) for row in extended["input_observations"]]
        least_squares_fit = extended["fit"]
    else:
        extended = None
        observations = [SkyObservation(**row) for row in validation["input_observations"]]
        least_squares_fit = validation["final_planetary_state_fit"]
    return validation, extended, observations, least_squares_fit


def default_output_path(extended_refit_path=None):
    if extended_refit_path is not None:
        return Path("orbit-state-posterior-joint-extendedps1-imagelevel.json")
    return Path("orbit-state-posterior-joint-exact-final.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation", type=Path, default=Path("ps1-validation-exact-metrics.json"))
    parser.add_argument("--extended-refit", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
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
    parser.add_argument("--chain-checkpoint", type=Path, default=None)
    parser.add_argument("--checkpoint-interval", type=int, default=500)
    parser.add_argument("--resume-chain-checkpoint", action="store_true")
    args = parser.parse_args()
    if args.out is None:
        args.out = default_output_path(args.extended_refit)

    validation, extended, observations, least_squares_fit = load_joint_inputs(args.validation, args.extended_refit)
    initial_state = least_squares_fit["initial_state_ecliptic"]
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
        chain_checkpoint_path=args.chain_checkpoint,
        checkpoint_interval=args.checkpoint_interval,
        resume_chain_checkpoint=args.resume_chain_checkpoint,
    )
    posterior["model"] = (
        "planetary-perturbed Cartesian-state posterior; retarded light time; "
        "TESS spacecraft and observatory topocentric observer states; "
        "joint TESS+Pan-STARRS astrometric position/mean-motion likelihood"
    )
    result = {
        "schema": "tno2-joint-planetary-posterior-v2-lineage" if extended is not None else "tno2-joint-planetary-posterior-v1",
        "mode": "joint TESS+Pan-STARRS planetary Cartesian posterior",
        "source_validation": str(args.validation),
        "input_manifest": {
            "validation_sha256": sha256_file(args.validation),
            "extended_refit_sha256": sha256_file(args.extended_refit) if args.extended_refit is not None else None,
            "initial_covariance_sha256": sha256_file(args.initial_covariance_json) if args.initial_covariance_json is not None else None,
        },
        "planetary_state_least_squares": least_squares_fit,
        "planetary_state_posterior": posterior,
        "extended_refit": str(args.extended_refit) if extended is not None else None,
        "input_observations": [observation.__dict__ for observation in observations],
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
