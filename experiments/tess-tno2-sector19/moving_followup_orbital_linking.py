"""Orbital scan-state linking test for moving-followup candidates.

The production hierarchical linker extrapolates scan-inverted heliocentric
tangent states linearly.  Over multi-year baselines orbital curvature makes
that approximation fail, so a consistency failure (such as the field-008
sector-7 outcome) cannot be interpreted as physical rejection.  This module
replaces the linear extrapolation with zero-revolution two-body Lambert
scanning from ``orbit_fit`` and measures positions and rates directly from
production scan candidates, so the same input evidence can be scored under
orbital dynamics.

Measurements are the apparent sky positions and angular rates of scan
candidates: positions are direct observables, and raw scan velocity
coefficients are the apparent plane-of-sky rates (the scan inversion into
heliocentric rates is only needed when propagating, not when measuring).
The TNO-2 production chain serves as the oracle: the same extraction and
fit must recover its known consistent chain before field-008 results are
interpreted.
"""
import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from orbit_fit import SkyObservation, evaluate_chain, scan_lambert_chain  # noqa: E402
from tess_ephemeris import TessEphemeris  # noqa: E402
from moving_followup_execution_validation import load_wcs  # noqa: E402

SCHEMA = "astro-moving-followup-orbital-linking-v1"
SCAN_CANDIDATES_KEY = "post_selection_candidate_matched_calibrations"


def scan_candidate(scan_metrics, rank):
    rows = scan_metrics.get(SCAN_CANDIDATES_KEY) or []
    for row in rows:
        if int(row["rank"]) == int(rank):
            return row
    raise ValueError(f"candidate rank {rank} not present in scan metrics")


def load_scan_observation(label, scan_metrics_path, fits_path, rank, ephemeris,
                          position_sigma_arcsec=10.0, rate_sigma_deg_day=1e-4,
                          rate_half_step_day=2.0):
    """Build a SkyObservation from one production scan candidate.

    Rates are finite-differenced in degrees on the sky directly from the
    pixel velocity, matching the validated ``observation_from_candidate``
    extraction used for the TNO-2 refined orbit fits.
    """
    metrics = json.loads(Path(scan_metrics_path).read_text(encoding="utf-8"))
    candidate = scan_candidate(metrics, rank)
    wcs = load_wcs(fits_path)
    ra, dec = wcs.pixel_to_world_values(float(candidate["x"]), float(candidate["y"]))
    ra1, dec1 = wcs.pixel_to_world_values(
        float(candidate["x"]) + float(candidate["vx"]),
        float(candidate["y"]) + float(candidate["vy"]),
    )
    dra = (float(ra1) - float(ra) + 180.0) % 360.0 - 180.0
    ddec = float(dec1) - float(dec)
    jd = float(metrics["reference_epoch_btjd"]) + 2457000.0
    half = float(rate_half_step_day)
    fields = {}
    position, velocity = ephemeris.state_ecliptic(jd)
    fields["observer_position_ecliptic_au"] = tuple(float(x) for x in position)
    fields["observer_velocity_ecliptic_au_day"] = tuple(float(x) for x in velocity)
    for sign, key_prefix in ((-1.0, "observer_rate_minus"), (1.0, "observer_rate_plus")):
        pos, vel = ephemeris.state_ecliptic(jd + sign * half)
        fields[f"{key_prefix}_position_ecliptic_au"] = tuple(float(x) for x in pos)
        fields[f"{key_prefix}_velocity_ecliptic_au_day"] = tuple(float(x) for x in vel)
    return SkyObservation(
        label=label,
        jd=jd,
        ra_deg=float(ra),
        dec_deg=float(dec),
        dra_deg_day=float(dra),
        ddec_deg_day=float(ddec),
        position_sigma_arcsec=float(position_sigma_arcsec),
        rate_sigma_deg_day=float(rate_sigma_deg_day),
        rate_half_step_day=half,
        measurement_lineage={
            "scan_metrics_path": str(scan_metrics_path),
            "fits_path": str(fits_path),
            "scan_metrics_sha256": metrics.get("sha256") or None,
            "candidate_rank": int(rank),
            "candidate": {k: candidate[k] for k in ("rank", "x", "y", "vx", "vy", "raw_matched_filter_snr") if k in candidate},
            "paper_consistency_passed": bool((candidate.get("paper_consistency") or {}).get("passed", False)),
        },
        **fields,
    )


def ephemeris_for_observations(specs, cache_dir="tess-ephemeris-cache", rate_half_step_day=2.0):
    windows = []
    for spec in specs:
        metrics = json.loads(Path(spec["scan_metrics_path"]).read_text(encoding="utf-8"))
        jd = float(metrics["reference_epoch_btjd"]) + 2457000.0
        half = float(rate_half_step_day)
        offsets = metrics.get("time_offset_range_days") or [-half, half]
        span = max(abs(float(x)) for x in offsets)
        windows.append((jd - max(half, span) - 0.5, jd + max(half, span) + 0.5))
    return TessEphemeris.load_windows(windows, cache_dir=cache_dir)


def load_observations(specs, ephemeris, **kwargs):
    observations = []
    for spec in specs:
        observations.append(load_scan_observation(
            spec["label"], spec["scan_metrics_path"], spec["fits_path"], spec["rank"], ephemeris,
            position_sigma_arcsec=kwargs.get("position_sigma_arcsec", 10.0),
            rate_sigma_deg_day=kwargs.get("rate_sigma_deg_day", 1e-4),
            rate_half_step_day=kwargs.get("rate_half_step_day", 2.0),
        ))
    return observations


def compact_chain_result(result):
    best = result["best"]
    return {
        "model": result["model"],
        "chi2": best["chi2"],
        "dof": best["dof"],
        "chi2_per_dof": best["chi2"] / max(1, best["dof"]),
        "physical": best["physical"],
        "rho1_au": best["rho1_au"],
        "rho2_au": best["rho2_au"],
        "elements": best["elements"],
        "epochs": [
            {
                "label": row["label"],
                "position_residual_arcsec": row["position_residual_arcsec"],
                "rate_residual_deg_day": row["rate_residual_deg_day"],
                "normalized_residuals": None,
            }
            for row in best["epochs"]
        ],
        "normalized_residuals": best["normalized_residuals"],
        "best_grid_physical": result["best_grid_physical"],
        "optimizer": result["optimizer"],
    }


def orbital_link(observations, distance_min=25.0, distance_max=160.0, distance_step=5.0,
                 position_sigma_arcsec=10.0, rate_sigma_deg_day=1e-4):
    return scan_lambert_chain(
        observations,
        distance_min=distance_min,
        distance_max=distance_max,
        distance_step=distance_step,
        position_sigma_arcsec=position_sigma_arcsec,
        rate_sigma_deg_day=rate_sigma_deg_day,
        light_time=True,
    )


def predict_apparent(chain_result, observation):
    """Predicted apparent position/rate for one observation under the fitted orbit."""
    from orbit_fit import dense_two_body_span, predict_observation_light_time

    state = chain_result["initial_state_ecliptic"]
    reference_jd = float(state["jd"])
    jd = float(observation.jd)
    half = float(observation.rate_half_step_day or 2.0)
    dense = dense_two_body_span(
        np.array(state["r_au"], dtype=float),
        np.array(state["v_au_day"], dtype=float),
        jd - half - reference_jd - 1.0,
        jd + half - reference_jd + 1.0,
        planetary=False,
        reference_jd=reference_jd,
    )
    return predict_observation_light_time(dense, reference_jd, jd, observation=observation)


def residual_against_prediction(prediction, observation):
    east, north = None, None
    from orbit_fit import tangent_basis, unit_vector

    observed_unit = unit_vector(observation.ra_deg, observation.dec_deg)
    predicted_unit = unit_vector(prediction["ra_deg"], prediction["dec_deg"])
    east, north = tangent_basis(observation.ra_deg, observation.dec_deg)
    delta = predicted_unit - observed_unit
    east_arcsec = float(np.degrees(np.dot(delta, east)) * 3600.0)
    north_arcsec = float(np.degrees(np.dot(delta, north)) * 3600.0)
    observed_east_rate = observation.dra_deg_day * np.cos(np.radians(observation.dec_deg))
    east_rate_residual = prediction["east_rate_deg_day"] - observed_east_rate
    north_rate_residual = prediction["north_rate_deg_day"] - observation.ddec_deg_day
    position_sigma = observation.position_sigma_arcsec or 10.0
    rate_sigma = observation.rate_sigma_deg_day or 1e-4
    return {
        "position_residual_arcsec": [east_arcsec, north_arcsec],
        "rate_residual_deg_day": [float(east_rate_residual), float(north_rate_residual)],
        "position_sigma_normalized": float(np.hypot(east_arcsec, north_arcsec) / position_sigma),
        "rate_sigma_normalized": float(np.hypot(east_rate_residual, north_rate_residual) / rate_sigma),
    }


def json_ready(payload):
    if isinstance(payload, dict):
        return {key: json_ready(value) for key, value in payload.items()}
    if isinstance(payload, (list, tuple)):
        return [json_ready(value) for value in payload]
    if isinstance(payload, np.ndarray):
        return json_ready(payload.tolist())
    if isinstance(payload, (np.floating, np.integer)):
        return payload.item()
    if isinstance(payload, float) and not np.isfinite(payload):
        return None
    return payload


# ---------------------------------------------------------------------------
# Scan-inversion seeded orbital linking (replaces linear extrapolation)
# ---------------------------------------------------------------------------

from moving_followup import circular_orbit_state_from_truth, scan_truth_from_detection  # noqa: E402
from orbit_fit import propagate_two_body  # noqa: E402
import link_epochs as le  # noqa: E402
from cross_epoch_injection_recovery import tangent_rate_from_pixel_velocity  # noqa: E402


def measured_apparent(scan_metrics_path, fits_path, rank):
    """Direct apparent-sky measurement from one production scan candidate.

    Positions are direct observables; raw scan velocity coefficients are the
    apparent plane-of-sky rates (the observer-path inversion is only needed
    when interpreting them as heliocentric motion).
    """
    metrics = json.loads(Path(scan_metrics_path).read_text(encoding="utf-8"))
    candidate = scan_candidate(metrics, rank)
    wcs = load_wcs(fits_path)
    ra, dec = wcs.pixel_to_world_values(float(candidate["x"]), float(candidate["y"]))
    east_rate, north_rate = tangent_rate_from_pixel_velocity(
        wcs, candidate["x"], candidate["y"], candidate["vx"], candidate["vy"], float(dec),
    )
    return {
        "scan_metrics": metrics,
        "candidate": candidate,
        "wcs": wcs,
        "ra_deg": float(ra),
        "dec_deg": float(dec),
        "east_rate_deg_day": float(east_rate),
        "north_rate_deg_day": float(north_rate),
        "reference_epoch_btjd": float(metrics["reference_epoch_btjd"]),
        "time_offset_range_days": [float(x) for x in metrics["time_offset_range_days"]],
    }


def predict_orbital_apparent(position0, velocity0, reference_epoch_btjd, target_epoch_btjd, ephemeris, half_step_day=1.0, window_offsets_days=None):
    """Apparent ra/dec and east/north rates under two-body propagation.

    Positions come from the heliocentric-propagated state minus the observer
    position; rates are finite differences of the same forward model, so the
    prediction is self-consistent in both position and rate.
    """
    def sky_at(epoch_btjd):
        dt = float(epoch_btjd) - float(reference_epoch_btjd)
        position, _ = propagate_two_body(position0, velocity0, dt)
        jd = float(epoch_btjd) + 2457000.0
        observer = np.asarray(ephemeris.position_equatorial(jd), dtype=float)
        geo = position - observer
        geo = geo / np.linalg.norm(geo)
        ra = float(np.degrees(np.arctan2(geo[1], geo[0])) % 360.0)
        dec = float(np.degrees(np.arcsin(np.clip(geo[2], -1.0, 1.0))))
        return ra, dec

    ra, dec = sky_at(target_epoch_btjd)
    # scan velocity coefficients are best-fit constant velocities over the
    # scan window, i.e. mean apparent rates; compare against the mean predicted
    # rate over the same window rather than an instantaneous rate.
    if window_offsets_days is not None:
        off_lo, off_hi = (float(x) for x in window_offsets_days)
    else:
        off_lo, off_hi = -float(half_step_day), float(half_step_day)
    ra_m, dec_m = sky_at(float(target_epoch_btjd) + off_lo)
    ra_p, dec_p = sky_at(float(target_epoch_btjd) + off_hi)
    span = off_hi - off_lo
    cos_dec = np.cos(np.radians(dec))
    east_rate = (((ra_p - ra_m + 180.0) % 360.0 - 180.0) * cos_dec) / span
    north_rate = (dec_p - dec_m) / span
    return {
        "ra_deg": ra,
        "dec_deg": dec,
        "east_rate_deg_day": float(east_rate),
        "north_rate_deg_day": float(north_rate),
    }


def orbital_chain_scan(discovery, targets, rho_grid, ephemeris, tangent_reference,
                       position_sigma_arcsec=10.0, rate_sigma_deg_day=1e-4, half_step_day=1.0):
    """Score zero-radial two-body chains seeded from the discovery scan state.

    The discovery candidate defines the initial state exactly at each trial
    distance (its measurement is therefore not double-counted in the score);
    residuals are measured apparent positions/rates at the target epochs.
    This is the curved replacement for the production linear extrapolation.
    """
    rows = []
    for rho in rho_grid:
        rho = float(rho)
        truth = scan_truth_from_detection(
            discovery["candidate"], discovery["scan_metrics"], discovery["wcs"],
            ephemeris, tangent_reference, distance_au=rho,
        )
        position0, velocity0, state_meta = circular_orbit_state_from_truth(
            truth, discovery["wcs"], discovery["candidate"]["x"], discovery["candidate"]["y"], ephemeris,
        )
        epoch_rows = []
        normalized = []
        for label, measured in sorted(targets.items(), key=lambda kv: kv[1]["reference_epoch_btjd"]):
            prediction = predict_orbital_apparent(
                position0, velocity0, discovery["reference_epoch_btjd"],
                measured["reference_epoch_btjd"], ephemeris, half_step_day=half_step_day,
            )
            cos_dec = np.cos(np.radians(measured["dec_deg"]))
            east_arcsec = le.wrapped_delta_ra(prediction["ra_deg"], measured["ra_deg"]) * cos_dec * 3600.0
            north_arcsec = (prediction["dec_deg"] - measured["dec_deg"]) * 3600.0
            east_rate_residual = prediction["east_rate_deg_day"] - measured["east_rate_deg_day"]
            north_rate_residual = prediction["north_rate_deg_day"] - measured["north_rate_deg_day"]
            parts = [
                east_arcsec / position_sigma_arcsec,
                north_arcsec / position_sigma_arcsec,
                east_rate_residual / rate_sigma_deg_day,
                north_rate_residual / rate_sigma_deg_day,
            ]
            normalized.extend(parts)
            epoch_rows.append({
                "label": label,
                "position_residual_arcsec": [float(east_arcsec), float(north_arcsec)],
                "rate_residual_deg_day": [float(east_rate_residual), float(north_rate_residual)],
                "normalized": [float(x) for x in parts],
                "prediction": {k: prediction[k] for k in ("ra_deg", "dec_deg", "east_rate_deg_day", "north_rate_deg_day")},
                "measured": {
                    "ra_deg": measured["ra_deg"], "dec_deg": measured["dec_deg"],
                    "east_rate_deg_day": measured["east_rate_deg_day"], "north_rate_deg_day": measured["north_rate_deg_day"],
                },
            })
        chi2 = float(np.sum(np.array(normalized) ** 2))
        rows.append({
            "distance_au": rho,
            "chi2": chi2,
            "dof": int(len(normalized) - 1),
            "epochs": epoch_rows,
            "seed_state": {
                "heliocentric_distance_au": state_meta["heliocentric_distance_au"],
                "zero_radial_velocity_model": state_meta["model"],
                "input_radial_velocity_au_day": state_meta["radial_velocity_au_day"],
            },
        })
    rows.sort(key=lambda row: row["chi2"])
    best = rows[0] if rows else None
    return {
        "model": "zero-radial two-body propagation seeded from scan-inverted discovery state; apparent positions and finite-difference rates compared in the observer frame",
        "best": best,
        "rho_curve": [{"distance_au": row["distance_au"], "chi2": row["chi2"]} for row in sorted(rows, key=lambda row: row["distance_au"])],
        "position_sigma_arcsec": float(position_sigma_arcsec),
        "rate_sigma_deg_day": float(rate_sigma_deg_day),
    }


# ---------------------------------------------------------------------------
# Least-squares orbital chain fitting
# ---------------------------------------------------------------------------

from orbit_fit import unit_vector, tangent_basis  # noqa: E402
from scipy.optimize import minimize  # noqa: E402


def heliocentric_state_from_scan_params(measured, ephemeris, rho, rho_dot, east_rate, north_rate):
    """3D heliocentric state at the scan reference epoch.

    The direction is fixed to the measured apparent position; rho scales the
    geocentric distance, the tangential velocity comes from angular rates in
    the tangent basis, and rho_dot is the geocentric radial velocity.
    """
    jd = float(measured["reference_epoch_btjd"]) + 2457000.0
    observer = np.asarray(ephemeris.position_equatorial(jd), dtype=float)
    u = unit_vector(measured["ra_deg"], measured["dec_deg"])
    east, north = tangent_basis(measured["ra_deg"], measured["dec_deg"])
    position = observer + float(rho) * u
    velocity = (
        float(rho_dot) * u
        + float(rho) * np.radians(float(east_rate)) * east
        + float(rho) * np.radians(float(north_rate)) * north
    )
    return position, velocity


def orbital_chi2(params, discovery, targets, ephemeris, position_sigma_arcsec, rate_sigma_deg_day, half_step_day=1.0):
    rho, rho_dot, east_rate, north_rate = params
    if rho < 5.0 or rho > 500.0:
        return 1e12
    position0, velocity0 = heliocentric_state_from_scan_params(
        discovery, ephemeris, rho, rho_dot, east_rate, north_rate,
    )
    if not np.all(np.isfinite(position0)) or not np.all(np.isfinite(velocity0)):
        return 1e12
    total = 0.0
    all_epochs = dict(targets)
    all_epochs[discovery["label"]] = discovery
    for label, measured in all_epochs.items():
        try:
            prediction = predict_orbital_apparent(
                position0, velocity0, discovery["reference_epoch_btjd"],
                measured["reference_epoch_btjd"], ephemeris, half_step_day=half_step_day,
                window_offsets_days=measured.get("time_offset_range_days"),
            )
        except Exception:
            return 1e12
        cos_dec = np.cos(np.radians(measured["dec_deg"]))
        east_arcsec = ((prediction["ra_deg"] - measured["ra_deg"] + 180.0) % 360.0 - 180.0) * cos_dec * 3600.0
        north_arcsec = (prediction["dec_deg"] - measured["dec_deg"]) * 3600.0
        east_rate_residual = prediction["east_rate_deg_day"] - measured["east_rate_deg_day"]
        north_rate_residual = prediction["north_rate_deg_day"] - measured["north_rate_deg_day"]
        total += (
            (east_arcsec / position_sigma_arcsec) ** 2
            + (north_arcsec / position_sigma_arcsec) ** 2
            + (east_rate_residual / rate_sigma_deg_day) ** 2
            + (north_rate_residual / rate_sigma_deg_day) ** 2
        )
    return float(total)


def fit_orbital_chain(discovery, targets, ephemeris, rho_grid=None,
                      position_sigma_arcsec=10.0, rate_sigma_deg_day=1e-4, half_step_day=1.0):
    """Least-squares orbital fit over (rho, rho_dot, east/north angular rates).

    Unlike exact-seed propagation, all epochs including the discovery enter
    the fit; the initial guess comes from the scan inversion at each trial
    distance and the best converged solution is refined by Nelder-Mead.
    """
    discovery = dict(discovery)
    discovery.setdefault("label", "discovery")
    rho_grid = rho_grid if rho_grid is not None else np.arange(30.0, 200.0, 10.0)
    starts = []
    for rho in rho_grid:
        try:
            vx = float(discovery["candidate"]["vx"])
            vy = float(discovery["candidate"]["vy"])
            east_rate = float(discovery["east_rate_deg_day"])
            north_rate = float(discovery["north_rate_deg_day"])
            starts.append((float(rho), 0.0, east_rate, north_rate))
        except Exception:
            continue
    best = None
    for start in starts:
        result = minimize(
            orbital_chi2, np.array(start, dtype=float),
            args=(discovery, targets, ephemeris, position_sigma_arcsec, rate_sigma_deg_day, half_step_day),
            method="Nelder-Mead",
            options={"maxiter": 2000, "xatol": 1e-6, "fatol": 1e-3},
        )
        if best is None or result.fun < best.fun:
            best = result
    if best is None:
        raise ValueError("orbital fit did not converge from any start")
    rho, rho_dot, east_rate, north_rate = (float(x) for x in best.x)
    position0, velocity0 = heliocentric_state_from_scan_params(
        discovery, ephemeris, rho, rho_dot, east_rate, north_rate,
    )
    epoch_rows = []
    normalized = []
    all_epochs = dict(targets)
    all_epochs[discovery["label"]] = discovery
    for label, measured in sorted(all_epochs.items(), key=lambda kv: kv[1]["reference_epoch_btjd"]):
        prediction = predict_orbital_apparent(
            position0, velocity0, discovery["reference_epoch_btjd"],
            measured["reference_epoch_btjd"], ephemeris, half_step_day=half_step_day,
            window_offsets_days=measured.get("time_offset_range_days"),
        )
        cos_dec = np.cos(np.radians(measured["dec_deg"]))
        east_arcsec = ((prediction["ra_deg"] - measured["ra_deg"] + 180.0) % 360.0 - 180.0) * cos_dec * 3600.0
        north_arcsec = (prediction["dec_deg"] - measured["dec_deg"]) * 3600.0
        east_rate_residual = prediction["east_rate_deg_day"] - measured["east_rate_deg_day"]
        north_rate_residual = prediction["north_rate_deg_day"] - measured["north_rate_deg_day"]
        parts = [
            east_arcsec / position_sigma_arcsec,
            north_arcsec / position_sigma_arcsec,
            east_rate_residual / rate_sigma_deg_day,
            north_rate_residual / rate_sigma_deg_day,
        ]
        normalized.extend(parts)
        epoch_rows.append({
            "label": label,
            "position_residual_arcsec": [float(east_arcsec), float(north_arcsec)],
            "rate_residual_deg_day": [float(east_rate_residual), float(north_rate_residual)],
            "normalized": [float(x) for x in parts],
            "prediction": {k: prediction[k] for k in ("ra_deg", "dec_deg", "east_rate_deg_day", "north_rate_deg_day")},
            "measured": {
                "ra_deg": measured["ra_deg"], "dec_deg": measured["dec_deg"],
                "east_rate_deg_day": measured["east_rate_deg_day"], "north_rate_deg_day": measured["north_rate_deg_day"],
            },
        })
    from orbit_fit import orbit_elements, EQUATORIAL_TO_ECLIPTIC
    elements_ecliptic = orbit_elements(
        EQUATORIAL_TO_ECLIPTIC @ position0, EQUATORIAL_TO_ECLIPTIC @ velocity0,
    )
    return {
        "model": "least-squares two-body fit over geocentric distance, radial velocity, and tangential angular rates at the discovery epoch; all epoch positions and rates fitted simultaneously",
        # the discovery position is exactly reproduced by construction (the
        # direction is anchored to it), so its two residuals carry no constraint
        "chi2": float(best.fun),
        "dof": int(len(normalized) - 4 - 2),
        "chi2_per_dof": float(best.fun) / max(1, len(normalized) - 4 - 2),
        "parameters": {
            "geocentric_distance_au": rho,
            "heliocentric_radial_velocity_along_los_au_day": rho_dot,
            "heliocentric_east_angular_coefficient_deg_day": east_rate,
            "heliocentric_north_angular_coefficient_deg_day": north_rate,
        },
        "parameters_note": (
            "velocity coefficients parametrize the object's heliocentric velocity in the "
            "(line-of-sight, east, north) basis at the discovery epoch; because the basis is "
            "complete the fit explores the full velocity space, but the coefficients are not "
            "observer-relative rates: the geocentric distance rate is rho_dot minus the "
            "observer velocity projected on the line of sight"
        ),
        "elements": elements_ecliptic,
        "epochs": epoch_rows,
        "normalized_residuals": [float(x) for x in normalized],
        "optimizer": {"success": bool(best.success), "message": str(best.message), "evaluations": int(best.nfev)},
        "position_sigma_arcsec": float(position_sigma_arcsec),
        "rate_sigma_deg_day": float(rate_sigma_deg_day),
        "initial_state_equatorial": {
            "epoch_btjd": float(discovery["reference_epoch_btjd"]),
            "position_au": [float(x) for x in position0],
            "velocity_au_day": [float(x) for x in velocity0],
        },
    }
