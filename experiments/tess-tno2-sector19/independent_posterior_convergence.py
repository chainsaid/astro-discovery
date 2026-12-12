"""Independent-chain convergence validation for the Cartesian-state posterior.

The production posterior uses interacting ensemble walkers. This module validates
that result with independently seeded single-state Metropolis chains, either
random-walk or independence Metropolis. The chains use the same likelihood and
uniform Cartesian bounds as the production posterior, but they do not share
proposals or states with one another.
"""
import argparse
import json
import multiprocessing
import time
from pathlib import Path

from artifact_manifest import sha256_file

import numpy as np

from joint_state_posterior import load_joint_inputs
from orbit_fit import json_ready
from orbit_state_posterior import (
    initialize_mcmc_worker,
    posterior_checkpoint_key,
    sampling_diagnostics_from_chain,
    state_log_probability,
    summarize_state_samples,
)


def metropolis_chain(log_probability, initial, proposal_cholesky, steps, seed):
    state = np.asarray(initial, dtype=float).copy()
    chol = np.asarray(proposal_cholesky, dtype=float)
    rng = np.random.default_rng(seed)
    current_log_prob = float(log_probability(state))
    chain = np.empty((int(steps), len(state)), dtype=float)
    chain_log_prob = np.empty(int(steps), dtype=float)
    accepted = 0
    for step in range(int(steps)):
        proposal = state + chol @ rng.normal(size=len(state))
        proposal_log_prob = float(log_probability(proposal))
        if np.isfinite(proposal_log_prob) and np.log(rng.random()) < proposal_log_prob - current_log_prob:
            state = proposal
            current_log_prob = proposal_log_prob
            accepted += 1
        chain[step] = state
        chain_log_prob[step] = current_log_prob
    return chain, chain_log_prob, accepted


def independence_metropolis_chain(log_probability, initial, proposal_mean, proposal_cholesky, steps, seed):
    state = np.asarray(initial, dtype=float).copy()
    mean = np.asarray(proposal_mean, dtype=float)
    chol = np.asarray(proposal_cholesky, dtype=float)
    rng = np.random.default_rng(seed)

    def propose():
        return mean + chol @ rng.normal(size=len(state))

    def log_proposal_density(row):
        delta = np.asarray(row, dtype=float) - mean
        whitened = np.linalg.solve(chol, delta)
        # The fixed Gaussian normalization cancels in the independence-Metropolis q ratio.
        return -0.5 * float(whitened @ whitened)

    current_log_prob = float(log_probability(state))
    current_log_q = log_proposal_density(state)
    chain = np.empty((int(steps), len(state)), dtype=float)
    chain_log_prob = np.empty(int(steps), dtype=float)
    accepted = 0
    for step in range(int(steps)):
        proposal = propose()
        proposal_log_prob = float(log_probability(proposal))
        proposal_log_q = log_proposal_density(proposal)
        log_acceptance = proposal_log_prob - current_log_prob + current_log_q - proposal_log_q
        if np.isfinite(proposal_log_prob) and np.log(rng.random()) < log_acceptance:
            state = proposal
            current_log_prob = proposal_log_prob
            current_log_q = proposal_log_q
            accepted += 1
        chain[step] = state
        chain_log_prob[step] = current_log_prob
    return chain, chain_log_prob, accepted


def _metropolis_worker(task):
    initial, proposal_cholesky, steps, seed_sequence, kernel, proposal_mean = task
    if kernel == "independence":
        return independence_metropolis_chain(
            state_log_probability,
            initial,
            proposal_mean,
            proposal_cholesky,
            steps,
            seed_sequence,
        )
    return metropolis_chain(
        state_log_probability,
        initial,
        proposal_cholesky,
        steps,
        seed_sequence,
    )


def posterior_bounds(center, position_half_width_au, velocity_half_width_au_day):
    center = np.asarray(center, dtype=float)
    lower = center.copy()
    upper = center.copy()
    lower[:3] -= float(position_half_width_au)
    upper[:3] += float(position_half_width_au)
    lower[3:] -= float(velocity_half_width_au_day)
    upper[3:] += float(velocity_half_width_au_day)
    return lower, upper


def target_context(observations, state_jd, lower, upper, position_sigma_arcsec, rate_sigma_deg_day):
    return {
        "observations": observations,
        "state_jd": float(state_jd),
        "bounds": (np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)),
        "position_sigma_arcsec": float(position_sigma_arcsec),
        "rate_sigma_deg_day": float(rate_sigma_deg_day),
    }


def overdispersed_initial_states(
    center,
    initial_covariance,
    covariance_scale,
    chains,
    seed,
    lower,
    upper,
    log_probability,
):
    rng = np.random.default_rng(seed)
    covariance = np.asarray(initial_covariance, dtype=float) * float(covariance_scale)
    rows = []
    attempts = []
    for _ in range(int(chains)):
        accepted = None
        for attempt in range(1, 10001):
            row = rng.multivariate_normal(np.asarray(center, dtype=float), covariance)
            if np.any(row < lower) or np.any(row > upper) or not np.isfinite(log_probability(row)):
                continue
            accepted = row
            attempts.append(attempt)
            break
        if accepted is None:
            raise RuntimeError("could not draw a finite-probability overdispersed initial state")
        rows.append(accepted)
    return np.asarray(rows, dtype=float), attempts


def independent_diagnostics(chain, log_prob, burn):
    chain_by_step = np.asarray(chain, dtype=float)[int(burn):]
    log_prob_by_step = np.asarray(log_prob, dtype=float)[int(burn):]
    diagnostics = sampling_diagnostics_from_chain(chain_by_step, log_prob_by_step)
    chain_medians = []
    for row in diagnostics.pop("walker_element_medians"):
        row = dict(row)
        row["chain"] = row.pop("walker")
        chain_medians.append(row)
    diagnostics["independent_chain_medians"] = chain_medians
    semimajor_medians = [row["semimajor_axis_au"] for row in chain_medians]
    diagnostics["independent_chain_semimajor_median_spread_au"] = (
        float(max(semimajor_medians) - min(semimajor_medians)) if semimajor_medians else float("nan")
    )
    flat = chain_by_step.reshape(-1, chain_by_step.shape[-1])
    finite = np.isfinite(log_prob_by_step.reshape(-1))
    flat = flat[finite]
    return chain_by_step, log_prob_by_step, flat, diagnostics


def stratified_thin_indices(steps, chains, max_samples):
    steps = int(steps)
    chains = int(chains)
    max_samples = int(max_samples)
    if steps <= 0 or chains <= 0 or max_samples <= 0:
        return np.array([], dtype=int)
    base = max_samples // chains
    remainder = max_samples % chains
    selected = []
    for chain in range(chains):
        count = base + (1 if chain < remainder else 0)
        count = min(count, steps)
        if count <= 0:
            continue
        step_indices = np.unique(np.linspace(0, steps - 1, count).round().astype(int))
        selected.extend(int(step) * chains + chain for step in step_indices)
    return np.array(sorted(selected), dtype=int)


def covariance_comparison(candidate_samples, reference_samples):
    candidate = np.cov(np.asarray(candidate_samples, dtype=float), rowvar=False)
    reference = np.cov(np.asarray(reference_samples, dtype=float), rowvar=False)
    reference_norm = float(np.linalg.norm(reference, ord="fro"))
    relative_error = float(np.linalg.norm(candidate - reference, ord="fro") / reference_norm) if reference_norm else None
    candidate_std = np.sqrt(np.diag(candidate))
    reference_std = np.sqrt(np.diag(reference))
    with np.errstate(divide="ignore", invalid="ignore"):
        candidate_corr = candidate / np.outer(candidate_std, candidate_std)
        reference_corr = reference / np.outer(reference_std, reference_std)
    return {
        "relative_covariance_frobenius_error": relative_error,
        "max_abs_correlation_delta": float(np.max(np.abs(candidate_corr - reference_corr))),
        "candidate_standard_deviations": [float(row) for row in candidate_std],
        "reference_standard_deviations": [float(row) for row in reference_std],
    }


def compare_orbital_summaries(candidate, reference):
    comparison = {}
    for key, reference_row in reference.items():
        if key not in candidate:
            continue
        reference_sigma = 0.5 * (float(reference_row["sigma68_low"]) + float(reference_row["sigma68_high"]))
        delta = float(candidate[key]["median"] - reference_row["median"])
        candidate_sigma = 0.5 * (float(candidate[key]["sigma68_low"]) + float(candidate[key]["sigma68_high"]))
        comparison[key] = {
            "candidate_median": float(candidate[key]["median"]),
            "reference_median": float(reference_row["median"]),
            "median_delta": delta,
            "candidate_mean_sigma68": float(candidate_sigma),
            "reference_mean_sigma68": float(reference_sigma),
            "sigma68_ratio": float(candidate_sigma / reference_sigma) if reference_sigma else None,
            "abs_delta_over_reference_sigma68": float(abs(delta) / reference_sigma) if reference_sigma else None,
        }
    return comparison


def run_independent_convergence(
    observations,
    initial_state,
    center_state,
    initial_covariance,
    production_posterior=None,
    chains=8,
    steps=20000,
    burn=5000,
    seed=20261212,
    workers=8,
    position_half_width_au=0.03,
    velocity_half_width_au_day=2e-5,
    position_sigma_arcsec=10.5,
    rate_sigma_deg_day=5e-4,
    proposal_covariance_scale=1.0,
    initial_covariance_scale=9.0,
    kernel="independence",
    chain_checkpoint=None,
):
    started = time.time()
    if int(chains) < 2:
        raise ValueError("at least two independent chains are required")
    if int(burn) >= int(steps):
        raise ValueError("burn must be smaller than steps")
    if float(proposal_covariance_scale) <= 0.0 or float(initial_covariance_scale) <= 0.0:
        raise ValueError("covariance scales must be positive")
    center = np.asarray(center_state, dtype=float)
    lower, upper = posterior_bounds(center, position_half_width_au, velocity_half_width_au_day)
    context = target_context(
        observations,
        float(initial_state["jd"]),
        lower,
        upper,
        position_sigma_arcsec,
        rate_sigma_deg_day,
    )
    initialize_mcmc_worker(context)
    initial_states, initial_attempts = overdispersed_initial_states(
        center,
        initial_covariance,
        initial_covariance_scale,
        chains,
        int(seed) + 1000003,
        lower,
        upper,
        state_log_probability,
    )
    proposal_covariance = np.asarray(initial_covariance, dtype=float) * float(proposal_covariance_scale)
    proposal_cholesky = np.linalg.cholesky(proposal_covariance)
    seed_sequence = np.random.SeedSequence(int(seed))
    child_seeds = seed_sequence.spawn(int(chains))
    tasks = [
        (initial_states[index], proposal_cholesky, int(steps), child_seeds[index], kernel, center)
        for index in range(int(chains))
    ]
    pool_context = multiprocessing.get_context("fork")
    with pool_context.Pool(
        processes=min(int(chains), int(workers)),
        initializer=initialize_mcmc_worker,
        initargs=(context,),
    ) as pool:
        results = pool.map(_metropolis_worker, tasks, chunksize=1)

    chain = np.stack([row[0] for row in results], axis=1)
    log_prob = np.stack([row[1] for row in results], axis=1)
    accepted = np.array([row[2] for row in results], dtype=np.int64)
    if chain_checkpoint is not None:
        chain_checkpoint = Path(chain_checkpoint)
        chain_checkpoint.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            chain_checkpoint,
            chain=chain,
            log_prob=log_prob,
            accepted=accepted,
            initial_states=initial_states,
        )

    chain_by_step, log_prob_by_step, flat, diagnostics = independent_diagnostics(chain, log_prob, burn)
    thin_indices = stratified_thin_indices(
        chain_by_step.shape[0],
        chain_by_step.shape[1],
        min(1000, len(flat)),
    )
    thinned = [list(map(float, row)) for row in flat[thin_indices]]
    orbital_summary = summarize_state_samples(flat)
    comparison = None
    covariance_metrics = None
    materially_shifted = None
    widths_materially_different = None
    width_ratio_range = None
    if production_posterior is not None:
        comparison = compare_orbital_summaries(
            orbital_summary,
            production_posterior["orbital_element_summary"],
        )
        ratios = [
            row["abs_delta_over_reference_sigma68"]
            for row in comparison.values()
            if row["abs_delta_over_reference_sigma68"] is not None
        ]
        width_ratios = [
            row["sigma68_ratio"]
            for row in comparison.values()
            if row["sigma68_ratio"] is not None
        ]
        covariance_metrics = covariance_comparison(flat, production_posterior["thinned_state_samples"])
        covariance_metrics["candidate_sample_count"] = int(len(flat))
        covariance_metrics["reference_sample_count"] = int(len(production_posterior["thinned_state_samples"]))
        materially_shifted = bool(ratios and max(ratios) > 1.0)
        widths_materially_different = bool(
            width_ratios and (min(width_ratios) < 2.0 / 3.0 or max(width_ratios) > 1.5)
        )
        width_ratio_range = [float(min(width_ratios)), float(max(width_ratios))] if width_ratios else None

    initial_log_prob = [float(state_log_probability(row)) for row in initial_states]
    burn_log_prob = log_prob[:int(burn)]
    kernel_note = (
        "The independence proposal is a Gaussian approximation tuned from the covariance initializer; the Metropolis correction makes the stationary target exact, but the validation cannot exclude isolated modes that the proposal never reaches."
        if str(kernel) == "independence"
        else "The random-walk proposal uses the covariance initializer as a preconditioner; the symmetric Metropolis correction makes the stationary target exact, although local mixing can remain slow in strongly correlated or nonlinear directions."
    )
    return {
        "mode": f"independent-chain {kernel}-Metropolis convergence validation for the planetary Cartesian-state posterior",
        "kernel": str(kernel),
        "chains": int(chains),
        "steps_per_chain": int(steps),
        "burn_per_chain": int(burn),
        "post_burn_sample_count": int(chain_by_step.shape[0] * chain_by_step.shape[1]),
        "seed": int(seed),
        "workers": int(workers),
        "input_observation_count": int(len(observations)),
        "posterior_input_key": posterior_checkpoint_key(
            observations,
            float(initial_state["jd"]),
            center,
            None,
            position_sigma_arcsec,
            rate_sigma_deg_day,
            position_half_width_au,
            velocity_half_width_au_day,
        ),
        "uniform_prior_half_widths": {
            "position_au": float(position_half_width_au),
            "velocity_au_day": float(velocity_half_width_au_day),
        },
        "initial_distribution": {
            "covariance_scale": float(initial_covariance_scale),
            "attempts_per_chain": [int(row) for row in initial_attempts],
            "overdispersed": True,
        },
        "proposal_distribution": {
            "kind": f"multivariate-normal {kernel} Metropolis",
            "covariance_scale": float(proposal_covariance_scale),
            "note": "Proposal covariance is pilot-tuned from the covariance initializer; the Metropolis target remains the production posterior likelihood and uniform Cartesian bounds.",
        },
        "acceptance_fraction_by_chain": [float(row / int(steps)) for row in accepted],
        "acceptance_fraction_mean": float(np.mean(accepted / int(steps))),
        "accepted_counts": [int(row) for row in accepted],
        "initial_log_prob_by_chain": initial_log_prob,
        "burnin_log_prob_median_first_half_by_chain": (
            [float(row) for row in np.median(burn_log_prob[: len(burn_log_prob) // 2], axis=0)]
            if len(burn_log_prob)
            else []
        ),
        "burnin_log_prob_median_second_half_by_chain": (
            [float(row) for row in np.median(burn_log_prob[len(burn_log_prob) // 2:], axis=0)]
            if len(burn_log_prob)
            else []
        ),
        "final_log_prob_by_chain": [float(row) for row in log_prob[-1]],
        "orbital_element_summary": orbital_summary,
        "production_posterior_comparison": comparison,
        "production_sample_covariance_comparison": covariance_metrics,
        "posterior_materially_shifted": materially_shifted,
        "posterior_sigma68_ratio_range": width_ratio_range,
        "posterior_widths_materially_different": widths_materially_different,
        "comparison_thresholds": {
            "median_shift_reference_sigma68": 1.0,
            "width_ratio_materially_different_outside": [2.0 / 3.0, 1.5],
        },
        "sampling_diagnostics": diagnostics,
        "thinned_state_samples": thinned,
        "runtime_seconds": float(time.time() - started),
        "note": "These are independently seeded single-state chains, unlike the interacting ensemble walkers used for the production posterior. " + kernel_note + " Split-Rhat/ESS are formal diagnostics but still not proofs of exact convergence.",
    }


def canonical_observation_rows(rows):
    return sorted(
        (json_ready(row) for row in rows),
        key=lambda row: (float(row["jd"]), str(row["label"])),
    )


def observation_inputs_match(observations, stored_rows):
    current = canonical_observation_rows([observation.__dict__ for observation in observations])
    stored = canonical_observation_rows(stored_rows)
    return current == stored


def optional_file_sha256(path):
    if path is None or not Path(path).exists():
        return None
    return sha256_file(path)


def default_output_path(kernel):
    if str(kernel) == "independence":
        return Path("independent-posterior-convergence-metrics.json")
    suffix = str(kernel).replace("-", "")
    return Path(f"independent-posterior-convergence-{suffix}-metrics.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation", type=Path, default=Path("ps1-validation-imagelevel-metrics.json"))
    parser.add_argument("--extended-refit", type=Path, default=Path("ps1-extended-orbit-refit-metrics.json"))
    parser.add_argument("--initial-covariance-json", type=Path, default=Path("orbit-extendedps1-initial-covariance.json"))
    parser.add_argument("--production-posterior", type=Path, default=Path("orbit-state-posterior-joint-extendedps1-imagelevel.json"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--chain-checkpoint", type=Path, default=None)
    parser.add_argument("--chains", type=int, default=8)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--burn", type=int, default=5000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--proposal-covariance-scale", type=float, default=1.0)
    parser.add_argument("--kernel", choices=("independence", "random-walk"), default="independence")
    parser.add_argument("--initial-covariance-scale", type=float, default=9.0)
    parser.add_argument("--position-half-width-au", type=float, default=0.03)
    parser.add_argument("--velocity-half-width-au-day", type=float, default=2e-5)
    args = parser.parse_args()
    if args.out is None:
        args.out = default_output_path(args.kernel)

    _, _, observations, least_squares_fit = load_joint_inputs(args.validation, args.extended_refit)
    initial_state = least_squares_fit["initial_state_ecliptic"]
    center_state = np.concatenate([initial_state["r_au"], initial_state["v_au_day"]]).astype(float)
    initial_covariance = np.array(
        json.loads(args.initial_covariance_json.read_text(encoding="utf-8"))["covariance"],
        dtype=float,
    )
    production_posterior = None
    if args.production_posterior is not None and args.production_posterior.exists():
        production_record = json.loads(args.production_posterior.read_text(encoding="utf-8"))
        stored_inputs = production_record.get("input_observations")
        if stored_inputs is None or not observation_inputs_match(observations, stored_inputs):
            raise ValueError("production posterior inputs do not match the independent-chain observations")
        production_posterior = production_record["planetary_state_posterior"]
    metrics = run_independent_convergence(
        observations,
        initial_state,
        center_state,
        initial_covariance,
        production_posterior=production_posterior,
        chains=args.chains,
        steps=args.steps,
        burn=args.burn,
        seed=args.seed,
        workers=args.workers,
        position_half_width_au=args.position_half_width_au,
        velocity_half_width_au_day=args.velocity_half_width_au_day,
        proposal_covariance_scale=args.proposal_covariance_scale,
        initial_covariance_scale=args.initial_covariance_scale,
        kernel=args.kernel,
        chain_checkpoint=args.chain_checkpoint,
    )
    metrics.update({
        "schema": "tno2-independent-posterior-convergence-v2-lineage",
        "input_manifest": {
            "validation": str(args.validation),
            "validation_sha256": sha256_file(args.validation),
            "extended_refit": str(args.extended_refit),
            "extended_refit_sha256": sha256_file(args.extended_refit),
            "initial_covariance": str(args.initial_covariance_json),
            "initial_covariance_sha256": sha256_file(args.initial_covariance_json),
            "production_posterior": str(args.production_posterior),
            "production_posterior_sha256": optional_file_sha256(args.production_posterior),
            "posterior_sha256": optional_file_sha256(args.production_posterior),
        },
    })
    args.out.write_text(json.dumps(json_ready(metrics), separators=(",", ":"), sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(args.out)}))


if __name__ == "__main__":
    main()
