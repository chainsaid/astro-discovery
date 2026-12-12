"""Planetary-perturbed Cartesian-state orbit posterior.

Unlike the Lambert posterior, this parameterization never imposes a two-body
transfer velocity.  Every posterior sample is a heliocentric Cartesian state
propagated with the same planetary force model used in its likelihood.
"""
import argparse
import json
import multiprocessing
import time
from pathlib import Path

import emcee
import numpy as np

from fit_refined_orbit import load_refined_observations
from orbit_fit import json_ready, orbit_elements, physical_orbit
from orbit_state_fit import evaluate_state, fit_state_orbit

_MCMC_CONTEXT = None


def initialize_mcmc_worker(context):
    global _MCMC_CONTEXT
    _MCMC_CONTEXT = context


def proposal_random_state(seed):
    seed = int(seed)
    if 0 <= seed < 2**32:
        return np.random.RandomState(seed).get_state()
    seed_material = np.random.SeedSequence(seed).generate_state(4, dtype=np.uint32)
    return np.random.RandomState(seed_material).get_state()


def seeded_ensemble_sampler(walkers, ndim, seed, pool=None):
    sampler = emcee.EnsembleSampler(int(walkers), int(ndim), state_log_probability, pool=pool)
    sampler.random_state = proposal_random_state(seed)
    return sampler


def state_log_probability(parameters):
    context = _MCMC_CONTEXT
    if context is None:
        raise RuntimeError("state posterior worker is uninitialized")
    parameters = np.asarray(parameters, dtype=float)
    lower, upper = context["bounds"]
    if np.any(parameters < lower) or np.any(parameters > upper):
        return -np.inf
    try:
        result = evaluate_state(
            context["observations"],
            context["state_jd"],
            parameters[:3],
            parameters[3:],
            position_sigma_arcsec=context["position_sigma_arcsec"],
            rate_sigma_deg_day=context["rate_sigma_deg_day"],
            light_time=True,
            planetary=True,
        )
    except (ValueError, FloatingPointError):
        return -np.inf
    if not result["physical"]:
        return -np.inf
    return -0.5 * result["chi2"]


def sampling_diagnostics_from_chain(chain_by_step, log_prob_by_step):
    """Compute walker and temporal diagnostics without flattening away step/walker axes."""
    chain_by_step = np.asarray(chain_by_step, dtype=float)
    log_prob_by_step = np.asarray(log_prob_by_step, dtype=float)
    walker_medians = []
    for walker in range(chain_by_step.shape[1]):
        walker_rows = chain_by_step[:, walker, :][np.isfinite(log_prob_by_step[:, walker])]
        if len(walker_rows) == 0:
            continue
        elements = [orbit_elements(row[:3], row[3:]) for row in walker_rows]
        walker_medians.append({
            "walker": int(walker),
            "semimajor_axis_au": float(np.median([row["semimajor_axis_au"] for row in elements])),
            "eccentricity": float(np.median([row["eccentricity"] for row in elements])),
        })
    half_step = chain_by_step.shape[0] // 2
    temporal_halves = []
    for part_chain, part_log_prob in (
        (chain_by_step[:half_step], log_prob_by_step[:half_step]),
        (chain_by_step[half_step:], log_prob_by_step[half_step:]),
    ):
        part = part_chain.reshape(-1, part_chain.shape[-1])[np.isfinite(part_log_prob.reshape(-1))]
        if len(part) == 0:
            continue
        elements = [orbit_elements(row[:3], row[3:]) for row in part]
        temporal_halves.append({
            "semimajor_axis_au": float(np.median([row["semimajor_axis_au"] for row in elements])),
            "eccentricity": float(np.median([row["eccentricity"] for row in elements])),
        })
    return {
        "walker_element_medians": walker_medians,
        "temporal_half_element_medians": temporal_halves,
        "note": "Ensemble spread and temporal-half comparisons are diagnostics only; they are not a formal convergence proof.",
    }


def summarize_state_samples(samples):
    elements = {key: [] for key in [
        "semimajor_axis_au",
        "eccentricity",
        "inclination_deg",
        "perihelion_au",
        "heliocentric_distance_au",
    ]}
    for state in samples:
        values = orbit_elements(state[:3], state[3:])
        if not physical_orbit(values):
            continue
        for key in elements:
            elements[key].append(values[key])
    summary = {}
    for key, values in elements.items():
        values = np.array(values, dtype=float)
        if len(values) == 0:
            continue
        median = float(np.median(values))
        summary[key] = {
            "median": median,
            "sigma68_low": float(median - np.percentile(values, 16)),
            "sigma68_high": float(np.percentile(values, 84) - median),
        }
    return summary


def run_state_posterior(
    observations,
    initial_state,
    center_state,
    position_sigma_arcsec=8.0,
    rate_sigma_deg_day=5e-4,
    walkers=12,
    steps=250,
    burn=100,
    seed=17,
    workers=1,
    position_half_width_au=1.0,
    velocity_half_width_au_day=2e-4,
    initial_position_scale_au=0.05,
    initial_velocity_scale_au_day=1e-5,
    initial_covariance=None,
):
    state_jd = float(initial_state["jd"])
    center = np.asarray(center_state, dtype=float)
    lower = center.copy()
    upper = center.copy()
    lower[:3] -= float(position_half_width_au)
    upper[:3] += float(position_half_width_au)
    lower[3:] -= float(velocity_half_width_au_day)
    upper[3:] += float(velocity_half_width_au_day)
    context = {
        "observations": observations,
        "state_jd": state_jd,
        "bounds": (lower, upper),
        "position_sigma_arcsec": float(position_sigma_arcsec),
        "rate_sigma_deg_day": float(rate_sigma_deg_day),
    }

    rng = np.random.default_rng(seed)
    scales = np.array([
        float(initial_position_scale_au),
        float(initial_position_scale_au),
        float(initial_position_scale_au),
        float(initial_velocity_scale_au_day),
        float(initial_velocity_scale_au_day),
        float(initial_velocity_scale_au_day),
    ])
    if initial_covariance is not None:
        initial = rng.multivariate_normal(center, np.asarray(initial_covariance, dtype=float), size=int(walkers))
    else:
        initial = center + scales * rng.normal(size=(int(walkers), len(center)))
    initial = np.clip(initial, lower + 1e-9, upper - 1e-9)
    started = time.time()
    if int(workers) > 1:
        pool_context = multiprocessing.get_context("fork")
        with pool_context.Pool(
            processes=int(workers),
            initializer=initialize_mcmc_worker,
            initargs=(context,),
        ) as pool:
            initialize_mcmc_worker(context)
            sampler = seeded_ensemble_sampler(int(walkers), len(center), int(seed), pool=pool)
            sampler.run_mcmc(initial, int(steps), progress=False)
    else:
        initialize_mcmc_worker(context)
        sampler = seeded_ensemble_sampler(int(walkers), len(center), int(seed))
        sampler.run_mcmc(initial, int(steps), progress=False)
    chain_by_step = sampler.get_chain(discard=int(burn), flat=False)
    log_prob_by_step = sampler.get_log_prob(discard=int(burn), flat=False)
    chain = chain_by_step.reshape(-1, chain_by_step.shape[-1])
    log_prob = log_prob_by_step.reshape(-1)
    finite = np.isfinite(log_prob)
    chain = chain[finite]
    log_prob = log_prob[finite]
    if len(chain) == 0:
        raise ValueError("state posterior produced no finite-probability samples")
    best_index = int(np.argmax(log_prob))
    best_state = np.array(chain[best_index], dtype=float)
    best_result = evaluate_state(
        observations,
        state_jd,
        best_state[:3],
        best_state[3:],
        position_sigma_arcsec=position_sigma_arcsec,
        rate_sigma_deg_day=rate_sigma_deg_day,
        light_time=True,
        planetary=True,
    )
    parameter_summary = {}
    labels = [
        "r_x_au", "r_y_au", "r_z_au",
        "v_x_au_day", "v_y_au_day", "v_z_au_day",
    ]
    for index, label in enumerate(labels):
        values = chain[:, index]
        median = float(np.median(values))
        parameter_summary[label] = {
            "median": median,
            "sigma68_low": float(median - np.percentile(values, 16)),
            "sigma68_high": float(np.percentile(values, 84) - median),
        }
    thin_indices = np.unique(np.linspace(0, len(chain) - 1, min(1000, len(chain))).round().astype(int))
    thinned = [list(map(float, row)) for row in chain[thin_indices]]

    sampling_diagnostics = sampling_diagnostics_from_chain(chain_by_step, log_prob_by_step)
    return {
        "model": "planetary-perturbed Cartesian-state posterior; retarded light time; TESS spacecraft observer states; astrometric sector-position/mean-motion likelihood",
        "walkers": int(walkers),
        "steps": int(steps),
        "burn": int(burn),
        "workers": int(workers),
        "seed": int(seed),
        "uniform_prior_half_widths": {
            "position_au": float(position_half_width_au),
            "velocity_au_day": float(velocity_half_width_au_day),
        },
        "initial_distribution": {
            "position_scale_au": float(initial_position_scale_au),
            "velocity_scale_au_day": float(initial_velocity_scale_au_day),
            "covariance": initial_covariance is not None,
        },
        "runtime_seconds": float(time.time() - started),
        "acceptance_fraction_mean": float(np.mean(sampler.acceptance_fraction)),
        "sample_count": int(len(chain)),
        "parameter_names": labels,
        "parameter_summary": parameter_summary,
        "orbital_element_summary": summarize_state_samples(chain[thin_indices]),
        "best_posterior_sample": best_result,
        "best_state_vector": {
            "jd": state_jd,
            "r_au": [float(x) for x in best_state[:3]],
            "v_au_day": [float(x) for x in best_state[3:]],
        },
        "thinned_state_samples": thinned,
        "sampling_diagnostics": sampling_diagnostics,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epoch", nargs=3, action="append", required=True,
                        metavar=("LABEL", "BLIND_METRICS", "CURVE_REFINED_JSON"))
    parser.add_argument("--initial-orbit", type=Path, default=Path("orbit-refined-metrics.json"))
    parser.add_argument("--out", type=Path, default=Path("orbit-state-posterior-metrics.json"))
    parser.add_argument("--position-sigma-arcsec", type=float, default=8.0)
    parser.add_argument("--rate-sigma-deg-day", type=float, default=5e-4)
    parser.add_argument("--walkers", type=int, default=12)
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--burn", type=int, default=100)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--position-half-width-au", type=float, default=1.0)
    parser.add_argument("--velocity-half-width-au-day", type=float, default=2e-4)
    parser.add_argument("--initial-position-scale-au", type=float, default=0.05)
    parser.add_argument("--initial-velocity-scale-au-day", type=float, default=1e-5)
    args = parser.parse_args()

    observations = load_refined_observations(args.epoch)
    initial = json.loads(Path(args.initial_orbit).read_text(encoding="utf-8"))["best"]["initial_state_ecliptic"]
    fit, center_state = fit_state_orbit(
        observations,
        initial,
        position_sigma_arcsec=args.position_sigma_arcsec,
        rate_sigma_deg_day=args.rate_sigma_deg_day,
        light_time=True,
        planetary=True,
        max_nfev=500,
    )
    posterior = run_state_posterior(
        observations,
        initial,
        center_state,
        position_sigma_arcsec=args.position_sigma_arcsec,
        rate_sigma_deg_day=args.rate_sigma_deg_day,
        walkers=args.walkers,
        steps=args.steps,
        burn=args.burn,
        seed=args.seed,
        workers=args.workers,
        position_half_width_au=args.position_half_width_au,
        velocity_half_width_au_day=args.velocity_half_width_au_day,
        initial_position_scale_au=args.initial_position_scale_au,
        initial_velocity_scale_au_day=args.initial_velocity_scale_au_day,
    )
    result = {
        "planetary_state_least_squares": fit,
        "planetary_state_posterior": posterior,
        "input_observations": [observation.__dict__ for observation in observations],
    }
    args.out.write_text(json.dumps(json_ready(result), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(json_ready({
        "fit_chi2": fit["chi2"],
        "fit_elements": fit["elements"],
        "posterior_elements": posterior["orbital_element_summary"],
        "acceptance_fraction_mean": posterior["acceptance_fraction_mean"],
        "runtime_seconds": posterior["runtime_seconds"],
    }), separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
