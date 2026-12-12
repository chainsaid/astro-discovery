"""Chain-level false-alarm diagnostic using synchronized scrambled-time scans."""
import argparse
import heapq
import itertools
import json
import math
import multiprocessing
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from blind_search import json_ready, mean_motion_velocity
import link_epochs as le


def convert_candidates(fits_path, candidates, slope_offset=0.0):
    with fits.open(fits_path) as hdul:
        wcs = WCS(hdul[2].header).celestial
    converted = []
    for candidate in candidates:
        ra, dec = wcs.pixel_to_world_values(candidate["x"], candidate["y"])
        jacobian = le.local_wcs_jacobian(wcs, candidate["x"], candidate["y"])
        vx, vy = candidate.get("mean_vx", candidate["vx"]), candidate.get("mean_vy", candidate["vy"])
        if "mean_vx" not in candidate or "mean_vy" not in candidate:
            vx, vy = mean_motion_velocity(candidate, slope_offset)
        dra = jacobian["dra_dx"] * vx + jacobian["dra_dy"] * vy
        ddec = jacobian["ddec_dx"] * vx + jacobian["ddec_dy"] * vy
        converted.append({
            **candidate,
            "mean_vx": float(vx),
            "mean_vy": float(vy),
            "ra_deg": float(ra),
            "dec_deg": float(dec),
            "dra_deg_day": float(dra),
            "ddec_deg_day": float(ddec),
        })
    return converted, [float(x) for x in wcs.wcs.crval]


def prepare_epoch(label, fits_path, blind_metrics_path, control_metrics_path):
    blind_metrics = json.loads(Path(blind_metrics_path).read_text(encoding="utf-8"))
    control_metrics = json.loads(Path(control_metrics_path).read_text(encoding="utf-8"))
    trials = control_metrics.get("control_candidates")
    if not trials:
        raise ValueError(f"{control_metrics_path}: no saved control candidates")
    identity_keys = ["sector", "rows_read", "cutout_shape"]
    mismatched = [
        key for key in identity_keys
        if key in blind_metrics and key in control_metrics and blind_metrics[key] != control_metrics[key]
    ]
    if not np.isclose(
        blind_metrics.get("reference_epoch_btjd", np.nan),
        control_metrics.get("reference_epoch_btjd", np.nan),
        rtol=0.0,
        atol=1e-9,
    ):
        mismatched.append("reference_epoch_btjd")
    if blind_metrics.get("fits_sha256") != control_metrics.get("fits_sha256"):
        for key in ["center_ra", "center_dec"]:
            if not np.isclose(blind_metrics.get(key, np.nan), control_metrics.get(key, np.nan), atol=2e-3):
                mismatched.append(key)
        if mismatched:
            mismatched.append("fits_sha256")
    if mismatched:
        raise ValueError(
            f"{control_metrics_path}: control metadata do not match the blind epoch ({', '.join(mismatched)})"
        )
    converted = []
    crval = None
    for candidates in trials:
        epoch_candidates, crval = convert_candidates(
            fits_path, candidates,
            slope_offset=float(control_metrics.get("quadratic_velocity_slope_offset_days", 0.0)),
        )
        converted.append(epoch_candidates)
    return {
        "label": label,
        "reference_epoch_btjd": float(blind_metrics["reference_epoch_btjd"]),
        "time_offset_range_days": blind_metrics.get("time_offset_range_days", [-12.5, 12.5]),
        "crval": crval,
        "trials": converted,
        "control_mode": control_metrics.get("mode"),
        "control_generation": control_metrics.get("control_generation"),
        "candidate_selection": (control_metrics.get("production_candidate_export") or {}).get(
            "selection_model", "raw clustered scan candidates"
        ),
    }


def observer_templates(prepared, ra_ref, dec_ref,
                       use_tess=True, ephemeris_cache="tess-ephemeris-cache", ephemeris_step_hours=3.0,
                       ephemeris_cache_only=False):
    templates = [{
        "label": item["label"],
        "reference_epoch_btjd": item["reference_epoch_btjd"],
        "time_offset_range_days": item["time_offset_range_days"],
        "candidates": [],
    } for item in prepared]
    east, north = le.tangent_basis(ra_ref, dec_ref)
    le.attach_observer_projection(
        templates, east, north,
        use_tess=use_tess,
        cache_dir=ephemeris_cache,
        step_hours=ephemeris_step_hours,
        cache_only=ephemeris_cache_only,
    )
    return templates


def link_trial_indices(prepared, templates, trial_indices, ra_ref, dec_ref,
                       position_sigma_deg=0.003, velocity_sigma_deg_day=0.0002):
    epochs = []
    for item, template, trial_index in zip(prepared, templates, trial_indices):
        candidates = item["trials"][int(trial_index)]
        epochs.append({
            **template,
            "candidates": candidates,
        })
    le.add_tangent_coordinates(epochs, ra_ref, dec_ref)
    return le.link_candidates(
        epochs,
        position_sigma_deg=position_sigma_deg,
        velocity_sigma_deg_day=velocity_sigma_deg_day,
    )


def link_trial(prepared, trial_index, ra_ref, dec_ref,
               position_sigma_deg=0.003, velocity_sigma_deg_day=0.0002,
               use_tess=True, ephemeris_cache="tess-ephemeris-cache", ephemeris_step_hours=3.0,
               ephemeris_cache_only=False):
    templates = observer_templates(
        prepared, ra_ref, dec_ref,
        use_tess=use_tess,
        ephemeris_cache=ephemeris_cache,
        ephemeris_step_hours=ephemeris_step_hours,
        ephemeris_cache_only=ephemeris_cache_only,
    )
    return link_trial_indices(
        prepared, templates, [trial_index] * len(prepared), ra_ref, dec_ref,
        position_sigma_deg=position_sigma_deg,
        velocity_sigma_deg_day=velocity_sigma_deg_day,
    )


def empty_chain_summary_row():
    return {
        "chi2": None,
        "distance_au": None,
        "epoch_ranks": {},
        "physical_distance": False,
        "chain_count": 0,
    }


def chain_summary_row(prepared, templates, trial_indices, ra_ref, dec_ref, position_sigma_deg, velocity_sigma_deg_day):
    linked = link_trial_indices(
        prepared, templates, trial_indices, ra_ref, dec_ref,
        position_sigma_deg=position_sigma_deg,
        velocity_sigma_deg_day=velocity_sigma_deg_day,
    )
    if not linked:
        return empty_chain_summary_row()
    physical = [row for row in linked if row["physical_distance"]]
    top = physical[0] if physical else linked[0]
    return {
        "chi2": top["chi2"],
        "distance_au": top["distance_au"],
        "epoch_ranks": top["epoch_ranks"],
        "physical_distance": top["physical_distance"],
        "chain_count": len(linked),
    }


def control_family_limitation(prepared):
    generations = {item.get("control_generation") for item in prepared}
    if generations == {"circular_time_shift"}:
        family = "Circular-shift controls preserve much of the temporal/spatial artifact covariance but are correlated reuses of the same noise realizations."
    elif generations == {"random_block_time_permutation"}:
        family = "Random block-permutation controls preserve short-range temporal covariance within blocks and provide more distinct realizations, but still reuse the same finite frames and break noise covariance at block boundaries."
    elif generations == {"random_time_permutation"}:
        family = "Random time-permutation controls provide more distinct realizations but destroy most temporal noise covariance, making them complementary rather than conservative artifact controls."
    else:
        family = "Mixed or unspecified control generations require family-specific interpretation."
    selections = {item.get("candidate_selection") for item in prepared}
    if selections == {"production raw-scan clustered candidates passing Han-style calibrated-S/N and segment-consistency cuts"}:
        selection_note = "Controls use the same production raw-scan clustering and Han-style consistency selection as the forward chain."
    else:
        selection_note = "Raw-cluster controls are conservative relative to consistency-vetted production selection."
    return (
        "Synchronized trials pair same-index controls; bootstrap trials independently mix control indices across epochs to enlarge the effective chain-control budget. "
        "This tests spurious cross-epoch geometrical/parallax coherence but is still an empirical diagnostic, not a formal global false-alarm probability. "
        + selection_note + " " + family
    )


def finite_chi2_values(rows):
    return [float(row["chi2"]) for row in rows if row.get("chi2") is not None]


def chi2_summary(rows):
    values = finite_chi2_values(rows)
    if not values:
        return {"median": None, "min": None, "max": None}
    return {
        "median": float(np.median(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def iter_bootstrap_jobs(prepared, count, seed, exhaustive=False):
    if exhaustive:
        combinations = itertools.product(*[range(len(item["trials"])) for item in prepared])
        total = math.prod(len(item["trials"]) for item in prepared)
        jobs = (
            (index, [int(value) for value in combination])
            for index, combination in enumerate(combinations)
        )
        return jobs, total, "exhaustive Cartesian product of cross-sector control-index combinations"
    rng = np.random.default_rng(seed)
    jobs = (
        (index, [int(rng.integers(0, len(item["trials"]))) for item in prepared])
        for index in range(int(count))
    )
    return jobs, int(count), "independent random bootstrap mixtures of cross-sector control indices"


def bootstrap_jobs(prepared, count, seed, exhaustive=False):
    jobs, _, method = iter_bootstrap_jobs(prepared, count, seed, exhaustive=exhaustive)
    return list(jobs), method


_CHAIN_CONTEXT = {}


def _initialize_chain_bootstrap(prepared, templates, ra_ref, dec_ref, position_sigma_deg, velocity_sigma_deg_day):
    _CHAIN_CONTEXT["prepared"] = prepared
    _CHAIN_CONTEXT["templates"] = templates
    _CHAIN_CONTEXT["ra_ref"] = ra_ref
    _CHAIN_CONTEXT["dec_ref"] = dec_ref
    _CHAIN_CONTEXT["position_sigma_deg"] = position_sigma_deg
    _CHAIN_CONTEXT["velocity_sigma_deg_day"] = velocity_sigma_deg_day


def _scan_chain_bootstrap(job):
    bootstrap_index, indices = job
    row = chain_summary_row(
        _CHAIN_CONTEXT["prepared"], _CHAIN_CONTEXT["templates"], indices,
        _CHAIN_CONTEXT["ra_ref"], _CHAIN_CONTEXT["dec_ref"],
        _CHAIN_CONTEXT["position_sigma_deg"], _CHAIN_CONTEXT["velocity_sigma_deg_day"],
    )
    return {
        "trial": int(bootstrap_index),
        "source_trials": [int(value) for value in indices],
        **row,
    }


def summarize_chain_bootstrap(prepared, templates, jobs, expected_count, ra_ref, dec_ref,
                              position_sigma_deg, velocity_sigma_deg_day, workers=1,
                              observed_chi2=None, chunksize=100, progress_interval=0):
    initargs = (prepared, templates, ra_ref, dec_ref, position_sigma_deg, velocity_sigma_deg_day)

    def consume(rows):
        count = 0
        finite_count = 0
        empty_count = 0
        exceedances = 0
        chi2_values = []
        best_heap = []
        for row in rows:
            count += 1
            chi2 = row.get("chi2")
            if chi2 is None:
                empty_count += 1
            else:
                finite_count += 1
                chi2 = float(chi2)
                chi2_values.append(chi2)
                if observed_chi2 is not None and chi2 <= float(observed_chi2):
                    exceedances += 1
                trial = int(row["trial"])
                entry = (-chi2, -trial, row)
                if len(best_heap) < 10:
                    heapq.heappush(best_heap, entry)
                elif entry[:2] > best_heap[0][:2]:
                    heapq.heapreplace(best_heap, entry)
            if progress_interval and count % int(progress_interval) == 0:
                print(f"evaluated chain controls: {count}/{expected_count}", flush=True)
        finite_rows = sorted(
            (entry[2] for entry in best_heap),
            key=lambda item: (item["chi2"], int(item["trial"])),
        )
        return {
            "count": count,
            "expected_count": int(expected_count),
            "finite_count": finite_count,
            "empty_count": empty_count,
            "exceedances": exceedances,
            "chi2_values": chi2_values,
            "best_finite_rows": finite_rows,
        }

    if int(workers) > 1 and int(expected_count) > 1:
        with multiprocessing.Pool(
            processes=int(workers),
            initializer=_initialize_chain_bootstrap,
            initargs=initargs,
        ) as pool:
            return consume(pool.imap(_scan_chain_bootstrap, jobs, chunksize=int(chunksize)))
    _initialize_chain_bootstrap(*initargs)
    return consume(map(_scan_chain_bootstrap, jobs))


def chi2_values_summary(values):
    if not values:
        return {"median": None, "min": None, "max": None}
    values = np.asarray(values, dtype=float)
    return {
        "median": float(np.median(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epoch", nargs=4, action="append", required=True,
                        metavar=("LABEL", "FITS", "BLIND_METRICS", "CONTROL_METRICS"))
    parser.add_argument("--out", type=Path, default=Path("chain-false-alarm-results"))
    parser.add_argument("--observed-chi2", type=float, required=True)
    parser.add_argument("--position-sigma-deg", type=float, default=0.003)
    parser.add_argument("--velocity-sigma-deg-day", type=float, default=0.0002)
    parser.add_argument("--ephemeris-cache", type=Path, default=Path("tess-ephemeris-cache"))
    parser.add_argument("--ephemeris-step-hours", type=float, default=3.0)
    parser.add_argument("--ephemeris-cache-only", action="store_true")
    parser.add_argument("--earth-center-observer", action="store_true")
    parser.add_argument("--bootstrap-count", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=11)
    parser.add_argument("--exhaustive-bootstrap", action="store_true", help="enumerate every independent combination of per-epoch control trials instead of random bootstrap mixtures")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--bootstrap-chunksize", type=int, default=100)
    parser.add_argument("--bootstrap-progress-interval", type=int, default=0)
    args = parser.parse_args()
    if len(args.epoch) < 2:
        parser.error("chain-level calibration requires at least two epochs")

    prepared = [
        prepare_epoch(label, Path(fits_path), Path(blind_path), Path(control_path))
        for label, fits_path, blind_path, control_path in args.epoch
    ]
    trial_count = min(len(item["trials"]) for item in prepared)
    ra_ref = float(np.mean([item["crval"][0] for item in prepared]))
    dec_ref = float(np.mean([item["crval"][1] for item in prepared]))

    templates = observer_templates(
        prepared, ra_ref, dec_ref,
        use_tess=not args.earth_center_observer,
        ephemeris_cache=args.ephemeris_cache,
        ephemeris_step_hours=args.ephemeris_step_hours,
        ephemeris_cache_only=args.ephemeris_cache_only,
    )
    rows = []
    for trial in range(trial_count):
        row = chain_summary_row(
            prepared, templates, [trial] * len(prepared), ra_ref, dec_ref,
            args.position_sigma_deg, args.velocity_sigma_deg_day,
        )
        rows.append({"trial": trial, **row})
        if (trial + 1) % 5 == 0:
            print(f"linked control trials: {trial + 1}/{trial_count}", flush=True)

    exceedances = int(np.count_nonzero([
        row["chi2"] is not None and row["chi2"] <= args.observed_chi2 for row in rows
    ]))

    jobs, bootstrap_expected_count, bootstrap_method = iter_bootstrap_jobs(
        prepared, args.bootstrap_count, args.bootstrap_seed,
        exhaustive=args.exhaustive_bootstrap,
    )
    bootstrap_summary = summarize_chain_bootstrap(
        prepared, templates, jobs, bootstrap_expected_count, ra_ref, dec_ref,
        args.position_sigma_deg, args.velocity_sigma_deg_day,
        workers=args.workers,
        observed_chi2=args.observed_chi2,
        chunksize=args.bootstrap_chunksize,
        progress_interval=args.bootstrap_progress_interval,
    )
    bootstrap_count = bootstrap_summary["count"]
    bootstrap_exceedances = bootstrap_summary["exceedances"]
    bootstrap_chi2_summary = chi2_values_summary(bootstrap_summary["chi2_values"])
    finite_bootstrap_rows = bootstrap_summary["best_finite_rows"]
    result = {
        "mode": "chain-level control false-alarm diagnostic",
        "limitation": control_family_limitation(prepared),
        "control_inputs": [
            {
                "label": item["label"],
                "mode": item.get("control_mode"),
                "control_generation": item.get("control_generation"),
                "candidate_selection": item.get("candidate_selection"),
            }
            for item in prepared
        ],
        "trial_count": trial_count,
        "observed_chi2": args.observed_chi2,
        "sigmas": {
            "position_deg": args.position_sigma_deg,
            "velocity_deg_day": args.velocity_sigma_deg_day,
        },
        "control_chi2_median": chi2_summary(rows)["median"],
        "control_chi2_min": chi2_summary(rows)["min"],
        "control_chi2_max": chi2_summary(rows)["max"],
        "control_empty_chain_count": int(sum(row["chi2"] is None for row in rows)),
        "control_finite_chain_count": int(sum(row["chi2"] is not None for row in rows)),
        "exceedances_chi2_le_observed": exceedances,
        "empirical_exceedance_rate": float((exceedances + 1) / (trial_count + 1)),
        "bootstrap_method": bootstrap_method,
        "bootstrap_count": int(bootstrap_count),
        "bootstrap_expected_count": bootstrap_summary["expected_count"],
        "bootstrap_count_matches_expected": bool(bootstrap_count == bootstrap_summary["expected_count"]),
        "bootstrap_chi2_median": bootstrap_chi2_summary["median"],
        "bootstrap_chi2_min": bootstrap_chi2_summary["min"],
        "bootstrap_chi2_max": bootstrap_chi2_summary["max"],
        "bootstrap_empty_chain_count": bootstrap_summary["empty_count"],
        "bootstrap_finite_chain_count": bootstrap_summary["finite_count"],
        "bootstrap_exceedances_chi2_le_observed": bootstrap_exceedances,
        "bootstrap_empirical_exceedance_rate": float(
            bootstrap_exceedances / bootstrap_count
            if args.exhaustive_bootstrap
            else (bootstrap_exceedances + 1) / (bootstrap_count + 1)
        ),
        "bootstrap_is_exact_control_ensemble": bool(args.exhaustive_bootstrap),
        "trials": rows,
        "bootstrap_best_finite_chains": finite_bootstrap_rows[:10],
        "bootstrap_trials_note": f"{bootstrap_count} independent control-index combinations were evaluated locally; only summary statistics and the ten lowest-chi2 finite chains are committed. The full outputs can be regenerated with chain_false_alarm.py.",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "chain-false-alarm-metrics.json").write_text(
        json.dumps(json_ready(result), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: result[k] for k in [
        "trial_count", "control_chi2_median", "control_chi2_min", "control_chi2_max",
        "exceedances_chi2_le_observed", "empirical_exceedance_rate",
        "bootstrap_count", "bootstrap_chi2_min", "bootstrap_exceedances_chi2_le_observed",
        "bootstrap_empirical_exceedance_rate"
    ]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
