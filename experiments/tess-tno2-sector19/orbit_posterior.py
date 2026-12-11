"""Astrometric two-body posterior for the refined TESS TNO chain.

The posterior is over each of the first two epochs' tangent-plane sky offset and
observer-object distance.  It uses the quadratic-refined TESS positions and mean
motions with explicit measurement/systematic sigmas.  This is not yet the full
image-likelihood posterior of Han et al.; the distinction is recorded in output.
"""
import argparse
import json
import time
from pathlib import Path

import emcee
import numpy as np
from scipy.optimize import least_squares

from fit_refined_orbit import load_refined_observations
from orbit_fit import evaluate_chain, json_ready


def evaluate_parameters(observations, parameters, position_sigma_arcsec, rate_sigma_deg_day, light_time=True, planetary=False):
    rho1, rho2, east1, north1, east2, north2 = parameters
    return evaluate_chain(
        observations,
        rho1,
        rho2,
        position_sigma_arcsec=position_sigma_arcsec,
        rate_sigma_deg_day=rate_sigma_deg_day,
        light_time=light_time,
        direction_offsets=[east1, north1, east2, north2],
        planetary=planetary,
    )


def parameter_names():
    return [
        "rho1_au",
        "rho2_au",
        "east1_offset_arcsec",
        "north1_offset_arcsec",
        "east2_offset_arcsec",
        "north2_offset_arcsec",
    ]


def fit_orbit_parameters(
    observations,
    initial,
    position_sigma_arcsec=8.0,
    rate_sigma_deg_day=5e-4,
    light_time=True,
    rho_bounds=(20.0, 120.0),
    offset_bound_arcsec=30.0,
    planetary=False,
):
    lower = [rho_bounds[0], rho_bounds[0], -offset_bound_arcsec, -offset_bound_arcsec, -offset_bound_arcsec, -offset_bound_arcsec]
    upper = [rho_bounds[1], rho_bounds[1], offset_bound_arcsec, offset_bound_arcsec, offset_bound_arcsec, offset_bound_arcsec]

    def residuals(parameters):
        try:
            result = evaluate_parameters(
                observations, parameters, position_sigma_arcsec, rate_sigma_deg_day, light_time=light_time, planetary=planetary
            )
        except (ValueError, FloatingPointError):
            return np.full(len(observations) * 4 + 2, 100.0)
        penalty = 0.0 if result["physical"] else 10.0
        return np.concatenate([result["normalized_residuals"], [penalty, penalty]])

    optimum = least_squares(
        residuals,
        np.array(initial, dtype=float),
        bounds=(np.array(lower), np.array(upper)),
        x_scale=np.array([5.0, 5.0, 3.0, 3.0, 3.0, 3.0]),
        # The Lambert solve is smooth physically but has roundoff-scale numerical
        # noise.  The default relative finite-difference step is small enough to
        # measure that noise as a false gradient and stop far from convergence.
        diff_step=1e-4,
        method="trf",
        max_nfev=300,
    )
    result = evaluate_parameters(
        observations, optimum.x, position_sigma_arcsec, rate_sigma_deg_day, light_time=light_time, planetary=planetary
    )
    result["parameter_values"] = dict(zip(parameter_names(), [float(x) for x in optimum.x]))
    result["astrometric_parameter_dof"] = int(len(result["normalized_residuals"]) - len(optimum.x))
    result["optimizer"] = {
        "success": bool(optimum.success),
        "message": str(optimum.message),
        "cost": float(optimum.cost),
        "optimality": float(optimum.optimality),
        "evaluations": int(optimum.nfev),
    }
    return result, optimum.x


def thinned_flat_indices(flat_length, target_count=2000, seed=12):
    count = min(int(target_count), int(flat_length))
    rng = np.random.default_rng(seed + 1)
    return np.sort(rng.choice(int(flat_length), size=count, replace=False))


def posterior_sampler(
    observations,
    center_parameters,
    position_sigma_arcsec=8.0,
    rate_sigma_deg_day=5e-4,
    light_time=True,
    rho_bounds=(20.0, 120.0),
    offset_bound_arcsec=30.0,
    walkers=16,
    steps=400,
    burn=150,
    seed=12,
    planetary=False,
):
    lower = np.array([rho_bounds[0], rho_bounds[0], -offset_bound_arcsec, -offset_bound_arcsec, -offset_bound_arcsec, -offset_bound_arcsec])
    upper = np.array([rho_bounds[1], rho_bounds[1], offset_bound_arcsec, offset_bound_arcsec, offset_bound_arcsec, offset_bound_arcsec])
    center = np.array(center_parameters, dtype=float)

    def log_probability(parameters):
        parameters = np.asarray(parameters)
        if np.any(parameters < lower) or np.any(parameters > upper):
            return -np.inf
        try:
            result = evaluate_parameters(
                observations, parameters, position_sigma_arcsec, rate_sigma_deg_day, light_time=light_time, planetary=planetary
            )
        except (ValueError, FloatingPointError):
            return -np.inf
        if not result["physical"]:
            return -np.inf
        return -0.5 * result["chi2"]

    rng = np.random.default_rng(seed)
    scales = np.array([0.3, 0.3, 0.25, 0.25, 0.25, 0.25])
    initial = center + scales * rng.normal(size=(walkers, len(center)))
    initial = np.clip(initial, lower + 1e-6, upper - 1e-6)
    sampler = emcee.EnsembleSampler(walkers, len(center), log_probability)
    started = time.time()
    sampler.run_mcmc(initial, steps, progress=False)
    chain = sampler.get_chain(discard=burn, flat=True)
    log_prob = sampler.get_log_prob(discard=burn, flat=True)
    rows = []
    thinned_parameters = []
    elements = {key: [] for key in ["semimajor_axis_au", "eccentricity", "inclination_deg", "perihelion_au", "heliocentric_distance_au"]}
    for parameters in chain[thinned_flat_indices(len(chain), seed=seed)]:
        result = evaluate_parameters(
            observations, parameters, position_sigma_arcsec, rate_sigma_deg_day, light_time=light_time, planetary=planetary
        )
        rows.append(result)
        thinned_parameters.append([float(x) for x in parameters])
        for key in elements:
            elements[key].append(result["elements"][key])
    summary = {}
    for key, values in elements.items():
        values = np.array(values, dtype=float)
        summary[key] = {
            "median": float(np.median(values)),
            "sigma68_low": float(np.median(values) - np.percentile(values, 16)),
            "sigma68_high": float(np.percentile(values, 84) - np.median(values)),
        }
    parameter_summary = {}
    for index, name in enumerate(parameter_names()):
        values = chain[:, index]
        parameter_summary[name] = {
            "median": float(np.median(values)),
            "sigma68_low": float(np.median(values) - np.percentile(values, 16)),
            "sigma68_high": float(np.percentile(values, 84) - np.median(values)),
        }
    best_index = int(np.argmax(log_prob))
    best_result = evaluate_parameters(
        observations, chain[best_index], position_sigma_arcsec, rate_sigma_deg_day, light_time=light_time, planetary=planetary
    )
    return {
        "model": ("astrometric planetary-perturbed posterior" if planetary else "astrometric two-body posterior") + " over two epochs' sky positions and distances; retarded light time; heliocentric Earth observer approximation",
        "walkers": int(walkers),
        "steps": int(steps),
        "burn": int(burn),
        "runtime_seconds": float(time.time() - started),
        "acceptance_fraction_mean": float(np.mean(sampler.acceptance_fraction)),
        "parameter_summary": parameter_summary,
        "orbital_element_summary": summary,
        "best_posterior_sample": best_result,
        "sample_count": int(len(chain)),
        "parameter_names": parameter_names(),
        "thinned_parameter_samples": thinned_parameters,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epoch", nargs=3, action="append", required=True,
                        metavar=("LABEL", "BLIND_METRICS", "CURVE_REFINED_JSON"))
    parser.add_argument("--initial-orbit", type=Path, default=Path("orbit-refined-metrics.json"))
    parser.add_argument("--out", type=Path, default=Path("orbit-posterior-metrics.json"))
    parser.add_argument("--position-sigma-arcsec", type=float, default=8.0)
    parser.add_argument("--rate-sigma-deg-day", type=float, default=5e-4)
    parser.add_argument("--walkers", type=int, default=16)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--burn", type=int, default=150)
    parser.add_argument("--no-light-time", action="store_true")
    args = parser.parse_args()

    observations = load_refined_observations(args.epoch)
    initial_orbit = json.loads(Path(args.initial_orbit).read_text(encoding="utf-8"))["best"]
    initial = [
        initial_orbit["rho1_au"], initial_orbit["rho2_au"], 0.0, 0.0, 0.0, 0.0,
    ]
    fit, parameters = fit_orbit_parameters(
        observations,
        initial,
        position_sigma_arcsec=args.position_sigma_arcsec,
        rate_sigma_deg_day=args.rate_sigma_deg_day,
        light_time=not args.no_light_time,
    )
    posterior = posterior_sampler(
        observations,
        parameters,
        position_sigma_arcsec=args.position_sigma_arcsec,
        rate_sigma_deg_day=args.rate_sigma_deg_day,
        light_time=not args.no_light_time,
        walkers=args.walkers,
        steps=args.steps,
        burn=args.burn,
    )
    result = {
        "least_squares_fit": fit,
        "posterior": posterior,
        "input_observations": [observation.__dict__ for observation in observations],
    }
    args.out.write_text(json.dumps(json_ready(result), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(json_ready({
        "fit_chi2": fit["chi2"],
        "fit_elements": fit["elements"],
        "posterior_elements": posterior["orbital_element_summary"],
        "acceptance_fraction_mean": posterior["acceptance_fraction_mean"],
    }), separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
