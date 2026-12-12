"""Planetary-perturbed Cartesian-state orbit posterior.

Unlike the Lambert posterior, this parameterization never imposes a two-body
transfer velocity.  Every posterior sample is a heliocentric Cartesian state
propagated with the same planetary force model used in its likelihood.
"""
import argparse
import hashlib
import json
import multiprocessing
import time
import warnings
from dataclasses import asdict
from pathlib import Path

import emcee
import numpy as np
from emcee.autocorr import AutocorrError
from scipy.stats import norm, rankdata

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


def restore_sampler_random_state(data):
    rng_name = str(data["rng_name"][0])
    if rng_name != "MT19937":
        raise ValueError(f"unsupported checkpoint RNG state {rng_name!r}")
    return (
        rng_name,
        np.asarray(data["rng_key"], dtype=np.uint32),
        int(data["rng_pos"][0]),
        int(data["rng_has_gauss"][0]),
        float(data["rng_cached_gauss"][0]),
    )


def write_sampler_checkpoint(path, sampler, chain=None, log_prob=None, accepted=None, runtime_seconds=None, checkpoint_key=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    last = sampler.get_last_sample()
    random_state = sampler.random_state
    chain_array = sampler.get_chain(flat=False) if chain is None else np.asarray(chain, dtype=float)
    log_prob_array = sampler.get_log_prob(flat=False) if log_prob is None else np.asarray(log_prob, dtype=float)
    payload = {
        "chain": chain_array,
        "log_prob": log_prob_array,
        "last_coords": np.asarray(last.coords, dtype=float),
        "iteration": np.array([int(chain_array.shape[0])], dtype=np.int64),
        "rng_name": np.array([str(random_state[0])]),
        "rng_key": np.asarray(random_state[1]),
        "rng_pos": np.array([int(random_state[2])], dtype=np.int64),
        "rng_has_gauss": np.array([int(random_state[3])], dtype=np.int64),
        "rng_cached_gauss": np.array([float(random_state[4])], dtype=float),
    }
    if checkpoint_key is not None:
        payload["checkpoint_key"] = np.array([str(checkpoint_key)])
    if accepted is not None:
        payload["accepted"] = np.asarray(accepted, dtype=np.int64)
    if runtime_seconds is not None:
        payload["runtime_seconds"] = np.array([float(runtime_seconds)], dtype=float)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **payload)
    temporary.replace(path)


def run_sampler_mcmc(
    sampler,
    initial,
    steps,
    checkpoint_path=None,
    checkpoint_interval=0,
    resume=False,
    checkpoint_key=None,
):
    steps = int(steps)
    started = time.time()
    prior_chain = None
    prior_log_prob = None
    prior_accepted = None
    prior_runtime_seconds = 0.0
    completed = 0
    state = initial
    if resume:
        checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None
        if checkpoint_path is None or not checkpoint_path.exists():
            raise FileNotFoundError("chain checkpoint requested for resume does not exist")
        data = np.load(checkpoint_path)
        prior_chain = np.asarray(data["chain"], dtype=float)
        prior_log_prob = np.asarray(data["log_prob"], dtype=float)
        completed = int(data["iteration"][0])
        if completed > steps:
            raise ValueError("checkpoint already has more steps than requested")
        stored_key = str(data["checkpoint_key"][0]) if "checkpoint_key" in data else None
        if checkpoint_key is not None and stored_key != checkpoint_key:
            raise ValueError("chain checkpoint was produced for different posterior inputs")
        state = np.asarray(data["last_coords"], dtype=float)
        sampler.random_state = restore_sampler_random_state(data)
        if "accepted" in data:
            prior_accepted = np.asarray(data["accepted"], dtype=np.int64)
        if "runtime_seconds" in data:
            prior_runtime_seconds = float(data["runtime_seconds"][0])

    def combined_chain():
        if int(getattr(sampler, "iteration", 0)) == 0 and prior_chain is not None:
            return prior_chain, prior_log_prob
        current_chain = sampler.get_chain(flat=False)
        current_log_prob = sampler.get_log_prob(flat=False)
        if prior_chain is None:
            return current_chain, current_log_prob
        if len(current_chain) == 0:
            return prior_chain, prior_log_prob
        return (
            np.concatenate([prior_chain, current_chain], axis=0),
            np.concatenate([prior_log_prob, current_log_prob], axis=0),
        )

    def cumulative_accepted():
        current = np.asarray(getattr(sampler.backend, "accepted", 0), dtype=np.int64).copy()
        if prior_accepted is not None and prior_accepted.shape == current.shape:
            return prior_accepted + current
        return current

    def sampling_metadata(completed_steps):
        accepted = cumulative_accepted()
        return {
            "accepted_counts": [int(value) for value in np.atleast_1d(accepted)],
            "acceptance_fraction_mean": float(np.mean(accepted / max(int(completed_steps), 1))),
            "runtime_seconds": float(prior_runtime_seconds + time.time() - started),
        }

    if checkpoint_path is None or int(checkpoint_interval) <= 0:
        if completed < steps:
            sampler.run_mcmc(state, steps - completed, progress=False)
        chain, log_prob = combined_chain()
        return chain, log_prob, sampling_metadata(steps)

    while completed < steps:
        count = min(int(checkpoint_interval), steps - completed)
        sampler.run_mcmc(state, count, progress=False)
        completed += count
        chain, log_prob = combined_chain()
        metadata = sampling_metadata(completed)
        write_sampler_checkpoint(
            checkpoint_path,
            sampler,
            chain=chain,
            log_prob=log_prob,
            accepted=metadata["accepted_counts"],
            runtime_seconds=metadata["runtime_seconds"],
            checkpoint_key=checkpoint_key,
        )
        state = None
    chain, log_prob = combined_chain()
    return chain, log_prob, sampling_metadata(steps)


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


def split_rhat_1d(values):
    values = np.asarray(values, dtype=float)
    steps, walkers = values.shape
    half = steps // 2
    if half < 2 or walkers < 1:
        return float("nan")
    split = np.concatenate([values[:half], values[steps - half:]], axis=1)
    chain_means = np.mean(split, axis=0)
    chain_variances = np.var(split, axis=0, ddof=1)
    within = float(np.mean(chain_variances))
    between = float(half * np.var(chain_means, ddof=1)) if split.shape[1] > 1 else 0.0
    if within == 0.0:
        return 1.0 if between == 0.0 else float("inf")
    marginal_variance = ((half - 1.0) / half) * within + between / half
    return float(np.sqrt(max(marginal_variance / within, 0.0)))


def rank_normalized(values):
    values = np.asarray(values, dtype=float)
    ranks = rankdata(values.reshape(-1), method="average").reshape(values.shape)
    return norm.ppf((ranks - 0.5) / ranks.size)


def autocorrelation_summary(values):
    total = int(values.shape[0] * values.shape[1])
    reliable = True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            tau = emcee.autocorr.integrated_time(values, c=5, tol=50, quiet=False)
        except AutocorrError as exc:
            tau = np.asarray(exc.tau, dtype=float)
            reliable = False
    tau = np.asarray(tau, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ess = total / tau
    if not np.all(np.isfinite(tau)) or np.any(tau <= 0.0) or not np.all(np.isfinite(ess)):
        reliable = False
    return tau, ess, reliable


def convergence_entry(values):
    values = np.asarray(values, dtype=float)
    tau, ess, reliable = autocorrelation_summary(values)
    folded = np.abs(values - np.median(values))
    return {
        "rank_normalized_split_rhat": split_rhat_1d(rank_normalized(values)),
        "folded_split_rhat": split_rhat_1d(rank_normalized(folded)),
        "raw_split_rhat": split_rhat_1d(values),
        "integrated_autocorrelation_steps": float(np.max(tau)),
        "effective_sample_size": float(np.min(ess)),
        "autocorrelation_estimate_reliable": bool(reliable),
    }


def sampling_diagnostics_from_chain(chain_by_step, log_prob_by_step):
    """Compute walker, temporal, split-Rhat, and autocorrelation diagnostics."""
    chain_by_step = np.asarray(chain_by_step, dtype=float)
    log_prob_by_step = np.asarray(log_prob_by_step, dtype=float)
    element_keys = [
        "semimajor_axis_au",
        "eccentricity",
        "inclination_deg",
        "perihelion_au",
        "heliocentric_distance_au",
    ]
    element_chain = np.full(chain_by_step.shape[:2] + (len(element_keys),), np.nan)
    for step in range(chain_by_step.shape[0]):
        for walker in range(chain_by_step.shape[1]):
            row = chain_by_step[step, walker]
            if not np.isfinite(log_prob_by_step[step, walker]):
                continue
            values = orbit_elements(row[:3], row[3:])
            element_chain[step, walker] = [values[key] for key in element_keys]

    walker_medians = []
    for walker in range(chain_by_step.shape[1]):
        finite = np.isfinite(element_chain[:, walker, 0])
        if not np.any(finite):
            continue
        walker_medians.append({
            "walker": int(walker),
            "semimajor_axis_au": float(np.median(element_chain[finite, walker, 0])),
            "eccentricity": float(np.median(element_chain[finite, walker, 1])),
        })
    half_step = chain_by_step.shape[0] // 2
    temporal_halves = []
    for part in (element_chain[:half_step], element_chain[half_step:]):
        flat = part.reshape(-1, len(element_keys))
        flat = flat[np.isfinite(flat[:, 0])]
        if len(flat) == 0:
            continue
        temporal_halves.append({
            "semimajor_axis_au": float(np.median(flat[:, 0])),
            "eccentricity": float(np.median(flat[:, 1])),
        })

    parameter_names = [
        "r_x_au", "r_y_au", "r_z_au",
        "v_x_au_day", "v_y_au_day", "v_z_au_day",
    ]
    parameter_diagnostics = {
        name: convergence_entry(chain_by_step[:, :, index])
        for index, name in enumerate(parameter_names)
    }
    element_diagnostics = {
        key: convergence_entry(element_chain[:, :, index])
        for index, key in enumerate(element_keys)
    }
    all_entries = list(parameter_diagnostics.values()) + list(element_diagnostics.values())
    finite_rhat = [entry["rank_normalized_split_rhat"] for entry in all_entries if np.isfinite(entry["rank_normalized_split_rhat"])]
    finite_folded_rhat = [entry["folded_split_rhat"] for entry in all_entries if np.isfinite(entry["folded_split_rhat"])]
    finite_ess = [entry["effective_sample_size"] for entry in all_entries if np.isfinite(entry["effective_sample_size"])]
    max_rhat = max(finite_rhat) if finite_rhat else float("nan")
    max_folded_rhat = max(finite_folded_rhat) if finite_folded_rhat else float("nan")
    max_reference_rhat = max(max_rhat, max_folded_rhat)
    min_ess = min(finite_ess) if finite_ess else 0.0
    reliable = all(entry["autocorrelation_estimate_reliable"] for entry in all_entries)
    return {
        "walker_element_medians": walker_medians,
        "temporal_half_element_medians": temporal_halves,
        "parameter_convergence": parameter_diagnostics,
        "orbital_element_convergence": element_diagnostics,
        "max_rank_normalized_split_rhat": float(max_rhat),
        "max_folded_split_rhat": float(max_folded_rhat),
        "max_reference_split_rhat": float(max_reference_rhat),
        "min_effective_sample_size": float(min_ess),
        "autocorrelation_estimates_reliable": bool(reliable),
        "passes_reference_convergence_thresholds": bool(reliable and max_reference_rhat < 1.01 and min_ess >= 400.0),
        "reference_thresholds": {
            "max_reference_split_rhat": 1.01,
            "min_effective_sample_size": 400,
            "autocorrelation_minimum_length_per_tau": 50,
        },
        "note": "Rank-normalized split-Rhat, folded split-Rhat, and Sokal integrated-autocorrelation estimates are formal MCMC diagnostics, not a proof of convergence. Folded split-Rhat diagnoses disagreement about posterior scale. Orbital-element diagnostics use nonlinear transformations of the Cartesian chain.",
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


def posterior_checkpoint_key(
    observations,
    state_jd,
    center,
    walkers,
    position_sigma_arcsec,
    rate_sigma_deg_day,
    position_half_width_au,
    velocity_half_width_au_day,
):
    ordered = sorted(observations, key=lambda row: (float(row.jd), str(row.label)))
    payload = {
        "observations": [asdict(row) for row in ordered],
        "state_jd": float(state_jd),
        "center_state": np.asarray(center, dtype=float),
        "walkers": int(walkers) if walkers is not None else None,
        "position_sigma_arcsec": float(position_sigma_arcsec),
        "rate_sigma_deg_day": float(rate_sigma_deg_day),
        "position_half_width_au": float(position_half_width_au),
        "velocity_half_width_au_day": float(velocity_half_width_au_day),
        "model": "planetary-lighttime-cartesian-v1",
    }
    encoded = json.dumps(json_ready(payload), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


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
    chain_checkpoint_path=None,
    checkpoint_interval=0,
    resume_chain_checkpoint=False,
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
    checkpoint_key = posterior_checkpoint_key(
        observations,
        state_jd,
        center,
        walkers,
        position_sigma_arcsec,
        rate_sigma_deg_day,
        position_half_width_au,
        velocity_half_width_au_day,
    )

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
    if int(workers) > 1:
        pool_context = multiprocessing.get_context("fork")
        with pool_context.Pool(
            processes=int(workers),
            initializer=initialize_mcmc_worker,
            initargs=(context,),
        ) as pool:
            initialize_mcmc_worker(context)
            sampler = seeded_ensemble_sampler(int(walkers), len(center), int(seed), pool=pool)
            full_chain, full_log_prob, sampler_metadata = run_sampler_mcmc(
                sampler, initial, int(steps),
                checkpoint_path=chain_checkpoint_path,
                checkpoint_interval=checkpoint_interval,
                resume=resume_chain_checkpoint,
                checkpoint_key=checkpoint_key,
            )
    else:
        initialize_mcmc_worker(context)
        sampler = seeded_ensemble_sampler(int(walkers), len(center), int(seed))
        full_chain, full_log_prob, sampler_metadata = run_sampler_mcmc(
            sampler, initial, int(steps),
            checkpoint_path=chain_checkpoint_path,
            checkpoint_interval=checkpoint_interval,
            resume=resume_chain_checkpoint,
            checkpoint_key=checkpoint_key,
        )
    sampling_finished = time.time()
    chain_by_step = full_chain[int(burn):]
    log_prob_by_step = full_log_prob[int(burn):]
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
        "runtime_seconds": float(sampler_metadata["runtime_seconds"] + time.time() - sampling_finished),
        "acceptance_fraction_mean": float(sampler_metadata["acceptance_fraction_mean"]),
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
