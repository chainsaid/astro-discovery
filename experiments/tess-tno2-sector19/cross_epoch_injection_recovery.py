"""End-to-end cross-epoch physical-object injection–chain recovery diagnostic.

Unlike ``curve_injection_recovery.py``, this harness propagates one consistent
linear-plus-parallax sky track across every epoch of a mining field.  It injects
that track into the raw binned flux of each epoch, scans each injected epoch
with its production scan settings, applies the production consistency filter,
and runs the production tangent-plane chain fit.  Outputs are sensitivity
diagnostics, not production evidence artifacts.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import blind_search
import chain_false_alarm as cf
import link_epochs as le
from astro_discovery.mining import load_config
from astro_discovery.mining.planner import acquired_fits_path, field_root, scan_dir, scan_metrics_path
from curve_injection_recovery import (
    ScanArgs,
    best_injection_match,
    exact_context,
    pixel_integrated_gaussian,
    random_injection_trials,
    reconstruct_static_models,
    reconstruction_settings,
    scan_residuals,
)
from gaia_pilot import load_residuals, quality_bins
from tess_ephemeris import TessEphemeris
from matched_filter_scan import matched_random_path_calibration, paper_consistency_verdict, prepare_matched_filter_frames
from production_chain_validation import circular_mean_ra_deg

SCHEMA = "astro-cross-epoch-injection-recovery-v1"


def tangent_position_from_pixel(wcs, x, y, ra_ref, dec_ref):
    ra, dec = wcs.pixel_to_world_values(float(x), float(y))
    cos_dec = np.cos(np.radians(dec_ref))
    return {
        "xi_deg": float(le.wrapped_delta_ra(ra, ra_ref) * cos_dec),
        "eta_deg": float(dec - dec_ref),
        "ra_deg": float(ra),
        "dec_deg": float(dec),
    }


def pixel_from_tangent_position(wcs, xi_deg, eta_deg, ra_ref, dec_ref):
    cos_dec = np.cos(np.radians(dec_ref))
    ra = (float(ra_ref) + float(xi_deg) / cos_dec) % 360.0
    dec = float(dec_ref) + float(eta_deg)
    x, y = wcs.world_to_pixel_values(ra, dec)
    return float(x), float(y), float(ra), float(dec)


def tangent_rate_from_pixel_velocity(wcs, x, y, vx, vy, dec_ref):
    jacobian = le.local_wcs_jacobian(wcs, x, y)
    cos_dec = np.cos(np.radians(dec_ref))
    dra = jacobian["dra_dx"] * float(vx) + jacobian["dra_dy"] * float(vy)
    ddec = jacobian["ddec_dx"] * float(vx) + jacobian["ddec_dy"] * float(vy)
    return float(dra * cos_dec), float(ddec)


def pixel_velocity_from_tangent_rate(wcs, x, y, vxi_deg_day, veta_deg_day, dec_ref):
    jacobian = le.local_wcs_jacobian(wcs, x, y)
    cos_dec = np.cos(np.radians(dec_ref))
    design = np.array([
        [jacobian["dra_dx"], jacobian["dra_dy"]],
        [jacobian["ddec_dx"], jacobian["ddec_dy"]],
    ], dtype=float)
    target = np.array([float(vxi_deg_day) / cos_dec, float(veta_deg_day)], dtype=float)
    vx, vy = np.linalg.solve(design, target)
    return float(vx), float(vy)


def exact_observer_projection(state, jd, tangent_reference):
    east, north = le.tangent_basis(tangent_reference["ra_deg"], tangent_reference["dec_deg"])
    position = state["tess_ephemeris"].position_equatorial(float(jd))
    return np.array([np.dot(position, east), np.dot(position, north)], dtype=float)


def exact_observer_derivative(state, jd, tangent_reference):
    east, north = le.tangent_basis(tangent_reference["ra_deg"], tangent_reference["dec_deg"])
    velocity = state["tess_ephemeris"].velocity_equatorial(float(jd))
    return np.array([np.dot(velocity, east), np.dot(velocity, north)], dtype=float)


def exact_track_centers(state, truth, tangent_reference):
    """Exact within-sector tangent-plane heliocentric-plus-parallax pixel centers."""
    centers_x = []
    centers_y = []
    parallax = float(truth["parallax_deg"])
    for btjd in np.asarray(state["tm"], dtype=float):
        dt = float(btjd) - float(truth["reference_epoch_btjd"])
        ep = exact_observer_projection(state, float(btjd) + 2457000.0, tangent_reference)
        xi = truth["heliocentric_reference_xi_deg"] + truth["heliocentric_rate_xi_deg_day"] * dt - parallax * float(ep[0])
        eta = truth["heliocentric_reference_eta_deg"] + truth["heliocentric_rate_eta_deg_day"] * dt - parallax * float(ep[1])
        x, y, _, _ = pixel_from_tangent_position(
            state["wcs"], xi, eta, tangent_reference["ra_deg"], tangent_reference["dec_deg"],
        )
        centers_x.append(x)
        centers_y.append(y)
    return np.asarray(centers_x, dtype=float), np.asarray(centers_y, dtype=float)


def centers_coverage_fraction(inverse_variance, weights, centers_x, centers_y, shape):
    ny, nx = shape
    inverse_variance = np.asarray(inverse_variance, dtype=float)
    weights = np.asarray(weights, dtype=float)
    total_weight = float(np.sum(weights))
    if total_weight <= 0.0:
        raise ValueError("scan weights must have positive coverage")
    sx = np.asarray(centers_x, dtype=float)
    sy = np.asarray(centers_y, dtype=float)
    x0 = np.floor(sx).astype(int)
    y0 = np.floor(sy).astype(int)
    inbounds = (x0 >= 0) & (y0 >= 0) & (x0 + 1 < nx) & (y0 + 1 < ny)
    positive = np.zeros(len(sx), dtype=bool)
    for i in np.flatnonzero(inbounds):
        fx = float(sx[i] - x0[i])
        fy = float(sy[i] - y0[i])
        frame = inverse_variance[i]
        iv_frame = (
            (1.0 - fx) * (1.0 - fy) * frame[y0[i], x0[i]]
            + fx * (1.0 - fy) * frame[y0[i], x0[i] + 1]
            + (1.0 - fx) * fy * frame[y0[i] + 1, x0[i]]
            + fx * fy * frame[y0[i] + 1, x0[i] + 1]
        )
        positive[i] = iv_frame > 0.0
    return float(np.sum(weights[positive]) / total_weight)


def expected_scan_trial(state, truth, tangent_reference):
    """Fit the scan's linear-plus-tabulated-residual parameterization to an exact injected track."""
    centers_x, centers_y = exact_track_centers(state, truth, tangent_reference)
    tau = np.asarray(state["context"]["tau"], dtype=float)
    weights = np.asarray(state["context"]["weights"], dtype=float)
    dx, dy = state["context"]["observer_path"].trial_offsets(tau, np.array([truth["distance_au"]], dtype=float))
    design = np.column_stack([np.ones(len(tau), dtype=float), tau])
    root_weights = np.sqrt(weights / np.sum(weights))
    x_residual = centers_x - dx[:, 0]
    y_residual = centers_y - dy[:, 0]
    x0, vx = np.linalg.lstsq(design * root_weights[:, None], x_residual * root_weights, rcond=None)[0]
    y0, vy = np.linalg.lstsq(design * root_weights[:, None], y_residual * root_weights, rcond=None)[0]
    return {
        "x": float(x0), "y": float(y0), "vx": float(vx), "vy": float(vy),
        "model": "weighted linear fit after subtracting the scan tabulated parallax residual at the injected distance",
    }


def inject_physical_track(raw_flux, state, truth, tangent_reference, total_flux):
    centers_x, centers_y = exact_track_centers(state, truth, tangent_reference)
    injection = pixel_integrated_gaussian(raw_flux.shape[1:], centers_x, centers_y, float(total_flux))
    return raw_flux + injection, {
        "x_range": [float(np.min(centers_x)), float(np.max(centers_x))],
        "y_range": [float(np.min(centers_y)), float(np.max(centers_y))],
        "center_count": int(len(centers_x)),
    }


def tangent_truth_from_first_pixel(state, x, y, vx, vy, ra_ref, dec_ref, pixel_scale):
    position = tangent_position_from_pixel(state["wcs"], x, y, ra_ref, dec_ref)
    vxi, veta = tangent_rate_from_pixel_velocity(state["wcs"], x, y, vx, vy, dec_ref)
    speed = float(np.hypot(vx, vy))
    distance = blind_search.circular_distance_from_speed(speed, pixel_scale)
    parallax = 57.29577951308232 / distance
    ep = state["observer_projection_au"]
    edot = state.get("observer_instant_derivative_au_day", state["observer_derivative_au_day"])
    return {
        "reference_epoch_btjd": float(state["reference_epoch_btjd"]),
        "heliocentric_reference_xi_deg": position["xi_deg"] + parallax * float(ep[0]),
        "heliocentric_reference_eta_deg": position["eta_deg"] + parallax * float(ep[1]),
        "heliocentric_rate_xi_deg_day": vxi + parallax * float(edot[0]),
        "heliocentric_rate_eta_deg_day": veta + parallax * float(edot[1]),
        "distance_au": float(distance),
        "parallax_deg": float(parallax),
    }


def propagate_truth_to_epochs(truth, states, ra_ref, dec_ref):
    ref0 = states[0]["reference_epoch_btjd"]
    rows = []
    for state in states:
        dt = state["reference_epoch_btjd"] - ref0
        ep = state["observer_projection_au"]
        edot = state.get("observer_instant_derivative_au_day", state["observer_derivative_au_day"])
        parallax = truth["parallax_deg"]
        xi = truth["heliocentric_reference_xi_deg"] + truth["heliocentric_rate_xi_deg_day"] * dt - parallax * float(ep[0])
        eta = truth["heliocentric_reference_eta_deg"] + truth["heliocentric_rate_eta_deg_day"] * dt - parallax * float(ep[1])
        vxi = truth["heliocentric_rate_xi_deg_day"] - parallax * float(edot[0])
        veta = truth["heliocentric_rate_eta_deg_day"] - parallax * float(edot[1])
        x, y, ra, dec = pixel_from_tangent_position(state["wcs"], xi, eta, ra_ref, dec_ref)
        vx, vy = pixel_velocity_from_tangent_rate(state["wcs"], x, y, vxi, veta, dec_ref)
        rows.append({
            "label": state["label"], "x": x, "y": y, "vx": vx, "vy": vy,
            "ra_deg": ra, "dec_deg": dec, "xi_deg": float(xi), "eta_deg": float(eta),
            "vxi_deg_day": float(vxi), "veta_deg_day": float(veta),
        })
    return rows


def production_consistency_rows(summary, numerator, inverse_variance, weights, context, noise_scale_factor, calibrate_candidates, use_gpu):
    rows = []
    for candidate in summary["clustered_candidates"][:int(calibrate_candidates)]:
        calibration = matched_random_path_calibration(
            candidate, numerator, inverse_variance, weights, context["tau"],
            context["vxs"], context["vys"], context["dx_offsets"], context["dy_offsets"],
            noise_scale_factor=noise_scale_factor, use_gpu=use_gpu,
        )
        verdict = paper_consistency_verdict(calibration)
        if verdict["passed"]:
            rows.append({
                "rank": int(candidate["rank"]),
                "x": int(candidate["x"]),
                "y": int(candidate["y"]),
                "vx": float(candidate["vx"]),
                "vy": float(candidate["vy"]),
                "z": float(calibration["fixed_trial"]["calibrated_matched_filter_snr"]),
            })
    return rows


def link_injected_candidates(epoch_rows):
    converted = []
    crvals = []
    for row in epoch_rows:
        candidates, crval = cf.convert_candidates(row["fits_path"], row["production_candidates"], slope_offset=0.0)
        converted.append(candidates)
        crvals.append(crval)
    ra_ref = circular_mean_ra_deg([row[0] for row in crvals])
    dec_ref = float(np.mean([row[1] for row in crvals]))
    templates = [{
        "label": row["label"],
        "reference_epoch_btjd": row["reference_epoch_btjd"],
        "time_offset_range_days": row["time_offset_range_days"],
        "candidates": [],
    } for row in epoch_rows]
    east, north = le.tangent_basis(ra_ref, dec_ref)
    le.attach_observer_projection(
        templates, east, north, use_tess=True, cache_dir=epoch_rows[0]["ephemeris_cache"],
        step_hours=epoch_rows[0]["ephemeris_step_hours"], cache_only=bool(epoch_rows[0].get("ephemeris_cache_only", False)),
    )
    epochs = [{**template, "candidates": candidates} for template, candidates in zip(templates, converted)]
    le.add_tangent_coordinates(epochs, ra_ref, dec_ref)
    return le.link_candidates(epochs), {"ra_deg": ra_ref, "dec_deg": dec_ref}


def best_chain_match(linked, truth_rows, truth, position_tolerance=2.0, rate_tolerance_deg_day=0.0004):
    matches = []
    for chain in linked:
        errors = {}
        for epoch_truth in truth_rows:
            position = chain["epoch_positions"].get(epoch_truth["label"])
            if position is None:
                errors[epoch_truth["label"]] = np.inf
                continue
            errors[epoch_truth["label"]] = float(np.hypot(position["x"] - epoch_truth["x"], position["y"] - epoch_truth["y"]))
        present = {k: v for k, v in errors.items() if np.isfinite(v)}
        # pair-tolerant validation: epochs the object is absent from (outside the cutout)
        # cannot appear in the chain; score only epochs the chain actually covers, and
        # require at least two covered epochs for the association to mean anything.
        if len(present) < 2:
            continue
        max_error = max(present.values())
        rate_error = float(np.hypot(
            chain["heliocentric_rate_xi_deg_day"] - truth["heliocentric_rate_xi_deg_day"],
            chain["heliocentric_rate_eta_deg_day"] - truth["heliocentric_rate_eta_deg_day"],
        ))
        if max_error <= float(position_tolerance) and rate_error <= float(rate_tolerance_deg_day):
            matches.append({
                **chain,
                "position_errors_px": errors,
                "max_position_error_px": max_error,
                "heliocentric_rate_error_deg_day": rate_error,
            })
    if not matches:
        return None
    return min(matches, key=lambda row: (row.get("physical_chain_rank") or 10**9, row["chain_rank"]))


def load_field_states(config, field, use_gpu=True):
    states = []
    for epoch in field.epochs:
        fits_path = acquired_fits_path(config, field, epoch)
        metrics_path = scan_metrics_path(config, field, epoch)
        cache_dir = scan_dir(config, field, epoch.label)
        settings = reconstruction_settings(metrics_path)
        ScanArgs.margin = int(settings["margin"])
        ScanArgs.cpu = not use_gpu
        source, wcs, _, residuals, coefficients = load_residuals(
            fits_path, cache_dir / "gaia-dr3-cache.ecsv", cache_dir / "gaia-residual-cache.npz",
            bin_hours=settings["bin_hours"], epsf_solver=settings["epsf_solver"],
        )
        use_bins, _ = quality_bins(residuals, coefficients, background_sigma=settings["background_outlier_sigma"])
        tm = source.time[use_bins]
        models = reconstruct_static_models(source, coefficients)
        raw_flux = source.flux[use_bins].astype(np.float64)
        static_models = models[use_bins].astype(np.float64)
        frozen_residuals = raw_flux - static_models
        null_numerator, null_inverse_variance, null_weights, _, _ = prepare_matched_filter_frames(
            frozen_residuals, tm, filter_sigma=settings["filter_sigma"],
        )
        scan_metrics = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
        context = exact_context(
            wcs, raw_flux.shape[1:], tm, null_weights, config.ephemeris_cache,
            cache_only=bool(config.scan_flags.get("ephemeris_cache_only", False)),
            velocity_step=settings["velocity_step"], reference_epoch=float(scan_metrics["reference_epoch_btjd"]),
            min_speed=settings["min_speed"], max_speed=settings["max_speed"],
            parallactic_cone_deg=settings["parallactic_cone_deg"], ephemeris_step_hours=settings["ephemeris_step_hours"],
            oriented_velocity_grid=settings["oriented_velocity_grid"],
        )
        if settings["noise_scale_factor"] is None:
            raise ValueError(f"{metrics_path}: scan metrics lack noise_calibration.noise_scale_factor")
        states.append({
            "label": epoch.label,
            "fits_path": fits_path,
            "metrics_path": metrics_path,
            "scan_metrics": scan_metrics,
            "settings": settings,
            "wcs": wcs,
            "reference_epoch_btjd": float(scan_metrics["reference_epoch_btjd"]),
            "time_offset_range_days": scan_metrics.get("time_offset_range_days", [-12.5, 12.5]),
            "raw_flux": raw_flux,
            "static_models": static_models,
            "tm": tm,
            "context": context,
            "null_inverse_variance": null_inverse_variance,
            "noise_scale_factor": float(settings["noise_scale_factor"]),
            "crval": [float(x) for x in wcs.wcs.crval],
            "ephemeris_cache": str(config.ephemeris_cache),
            "ephemeris_step_hours": float(settings["ephemeris_step_hours"]),
            "ephemeris_cache_only": bool(config.scan_flags.get("ephemeris_cache_only", False)),
        })
    ra_ref = circular_mean_ra_deg([state["crval"][0] for state in states])
    dec_ref = float(np.mean([state["crval"][1] for state in states]))
    templates = [{
        "label": state["label"],
        "reference_epoch_btjd": state["reference_epoch_btjd"],
        "time_offset_range_days": state["time_offset_range_days"],
    } for state in states]
    east, north = le.tangent_basis(ra_ref, dec_ref)
    le.attach_observer_projection(
        templates, east, north, use_tess=True, cache_dir=config.ephemeris_cache,
        step_hours=states[0]["ephemeris_step_hours"], cache_only=bool(config.scan_flags.get("ephemeris_cache_only", False)),
    )
    tess_ephemeris = TessEphemeris.load_windows([
        (state["reference_epoch_btjd"] + 2457000.0 + min(state.get("time_offset_range_days", [-12.5, 12.5])) - 0.25,
         state["reference_epoch_btjd"] + 2457000.0 + max(state.get("time_offset_range_days", [-12.5, 12.5])) + 0.25)
        for state in states
    ], cache_dir=config.ephemeris_cache, step_hours=states[0]["ephemeris_step_hours"],
        cache_only=bool(config.scan_flags.get("ephemeris_cache_only", False)))
    tangent_reference = {"ra_deg": ra_ref, "dec_deg": dec_ref}
    for state, template in zip(states, templates):
        state["observer_projection_au"] = template["earth_projection_au"]
        state["observer_derivative_au_day"] = template["earth_derivative_au_day"]
        state["tess_ephemeris"] = tess_ephemeris
        state["observer_instant_derivative_au_day"] = exact_observer_derivative(
            state, state["reference_epoch_btjd"] + 2457000.0, tangent_reference,
        )
    return states, tangent_reference


def generate_physical_tracks(states, tangent_reference, count, seed, margin, min_coverage=0.9, min_epochs_covered=None):
    first = states[0]
    shape = first["raw_flux"].shape[1:]
    pixel_scale = blind_search.pixel_scale_deg(first["wcs"], shape)
    sample_count = max(50, int(count) * 20)
    positions, velocities = random_injection_trials(
        first["context"], first["null_inverse_variance"], shape, sample_count, seed, margin,
        min_coverage=min_coverage,
    )
    tracks = []
    rejected = []
    for (x, y), (vx, vy) in zip(positions, velocities):
        truth = tangent_truth_from_first_pixel(first, x, y, vx, vy, tangent_reference["ra_deg"], tangent_reference["dec_deg"], pixel_scale)
        rows = propagate_truth_to_epochs(truth, states, tangent_reference["ra_deg"], tangent_reference["dec_deg"])
        coverages = []
        for state, row in zip(states, rows):
            velocity_index = int(np.argmin((state["context"]["vxs"] - row["vx"])**2 + (state["context"]["vys"] - row["vy"])**2))
            row["velocity_grid_index"] = velocity_index
            row["grid_vx"] = float(state["context"]["vxs"][velocity_index])
            row["grid_vy"] = float(state["context"]["vys"][velocity_index])
            centers_x, centers_y = exact_track_centers(state, truth, tangent_reference)
            row["coverage_fraction"] = centers_coverage_fraction(
                state["null_inverse_variance"], state["context"]["weights"], centers_x, centers_y, state["raw_flux"].shape[1:],
            )
            coverages.append(row["coverage_fraction"])
        required = len(states) if min_epochs_covered is None else int(min_epochs_covered)
        usable = sum(1 for c in coverages if c >= float(min_coverage)) >= required
        if usable:
            tracks.append({"first_pixel": {"x": x, "y": y, "vx": vx, "vy": vy}, **truth, "epochs": rows})
        else:
            rejected.append({
                "first_pixel": {"x": x, "y": y, "vx": vx, "vy": vy},
                "distance_au": truth["distance_au"],
                "epoch_coverage": {row["label"]: row["coverage_fraction"] for row in rows},
                "epoch_positions": {row["label"]: [row["x"], row["y"]] for row in rows},
            })
        if len(tracks) >= int(count):
            break
    if len(tracks) < int(count):
        raise ValueError(
            f"generated only {len(tracks)} usable cross-epoch tracks from {len(positions)} first-epoch trials; "
            f"first rejections={blind_search.json_ready(rejected[:3])}"
        )
    return tracks[:int(count)]


def geometric_track_statistics(states, tangent_reference, sample_count, seed, margin, min_coverage=0.9):
    first = states[0]
    shape = first["raw_flux"].shape[1:]
    pixel_scale = blind_search.pixel_scale_deg(first["wcs"], shape)
    positions, velocities = random_injection_trials(
        first["context"], first["null_inverse_variance"], shape, int(sample_count), seed, margin,
        min_coverage=min_coverage,
    )
    rows = []
    for (x, y), (vx, vy) in zip(positions, velocities):
        truth = tangent_truth_from_first_pixel(first, x, y, vx, vy, tangent_reference["ra_deg"], tangent_reference["dec_deg"], pixel_scale)
        epoch_rows = propagate_truth_to_epochs(truth, states, tangent_reference["ra_deg"], tangent_reference["dec_deg"])
        coverages = []
        positions_by_epoch = {}
        for state, row in zip(states, epoch_rows):
            centers_x, centers_y = exact_track_centers(state, truth, tangent_reference)
            coverage = centers_coverage_fraction(
                state["null_inverse_variance"], state["context"]["weights"], centers_x, centers_y, state["raw_flux"].shape[1:],
            )
            coverages.append(float(coverage))
            positions_by_epoch[state["label"]] = [row["x"], row["y"]]
        first_xi = epoch_rows[0]["xi_deg"]
        first_eta = epoch_rows[0]["eta_deg"]
        max_displacement = max(
            float(np.hypot(row["xi_deg"] - first_xi, row["eta_deg"] - first_eta))
            for row in epoch_rows
        )
        rows.append({
            "first_pixel": {"x": x, "y": y, "vx": vx, "vy": vy},
            "distance_au": truth["distance_au"],
            "min_coverage_fraction": min(coverages),
            "coverage_fractions": coverages,
            "max_displacement_deg": max_displacement,
            "epoch_displacements_deg": {
                row["label"]: float(np.hypot(row["xi_deg"] - first_xi, row["eta_deg"] - first_eta))
                for row in epoch_rows
            },
            "usable": min(coverages) >= float(min_coverage),
            "epoch_positions": positions_by_epoch,
        })
    usable = [row for row in rows if row["usable"]]
    minima = np.array([row["min_coverage_fraction"] for row in rows], dtype=float)
    distances = np.array([row["distance_au"] for row in rows], dtype=float)
    displacements = np.array([row["max_displacement_deg"] for row in rows], dtype=float)
    return {
        "sample_count": len(rows),
        "usable_count": len(usable),
        "usable_fraction": len(usable) / len(rows) if rows else None,
        "min_coverage_quantiles": {
            "p0": float(np.min(minima)) if len(minima) else None,
            "p50": float(np.median(minima)) if len(minima) else None,
            "p90": float(np.quantile(minima, 0.9)) if len(minima) else None,
            "p100": float(np.max(minima)) if len(minima) else None,
        },
        "distance_au_quantiles": {
            "p0": float(np.min(distances)) if len(distances) else None,
            "p50": float(np.median(distances)) if len(distances) else None,
            "p100": float(np.max(distances)) if len(distances) else None,
        },
        "max_displacement_deg_quantiles": {
            "p50": float(np.median(displacements)) if len(displacements) else None,
            "p90": float(np.quantile(displacements, 0.9)) if len(displacements) else None,
            "p100": float(np.max(displacements)) if len(displacements) else None,
        },
        "epoch_displacement_deg_quantiles": {
            label: {
                "p50": float(np.median([row["epoch_displacements_deg"][label] for row in rows])) if rows else None,
                "p90": float(np.quantile([row["epoch_displacements_deg"][label] for row in rows], 0.9)) if rows else None,
            }
            for label in [state["label"] for state in states]
        },
        "best_examples": sorted(rows, key=lambda row: row["min_coverage_fraction"], reverse=True)[:5],
        "model": "scan-domain first-epoch trials propagated as linear tangent-plane heliocentric motion plus exact within-sector TESS parallax; usability requires positive-variance coverage in every fixed field epoch",
    }


def run_cross_epoch_injection(states, tangent_reference, tracks, fluxes, use_gpu=True, max_chain_rank=10, chain_rate_tolerance_deg_day=0.0004):
    flux_rows = []
    started = time.time()
    for flux in fluxes:
        trial_rows = []
        for trial_index, track in enumerate(tracks):
            epoch_rows = []
            per_epoch_matches = []
            for state, truth in zip(states, track["epochs"]):
                injected_raw, injection_meta = inject_physical_track(
                    state["raw_flux"], state, track, tangent_reference, float(flux),
                )
                injected_residuals = injected_raw - state["static_models"]
                ScanArgs.margin = int(state["settings"]["margin"])
                summary, numerator, inverse_variance, weights, _ = scan_residuals(
                    injected_residuals, state["tm"], state["context"], state["noise_scale_factor"],
                    filter_sigma=state["settings"]["filter_sigma"],
                )
                scan_truth = expected_scan_trial(state, track, tangent_reference)
                match, _ = best_injection_match(summary["clustered_candidates"], scan_truth)
                production_rows = production_consistency_rows(
                    summary, numerator, inverse_variance, weights, state["context"], state["noise_scale_factor"],
                    state["settings"]["calibrate_candidates"], use_gpu,
                )
                per_epoch_matches.append({
                    "label": state["label"],
                    "injection": injection_meta,
                    "expected_scan_trial": scan_truth,
                    "scan_match": match,
                    "production_candidate_count": len(production_rows),
                    "truth_detected_in_production_candidates": any(
                        np.hypot(row["x"] - scan_truth["x"], row["y"] - scan_truth["y"]) <= 2.0
                        and np.hypot(row["vx"] - scan_truth["vx"], row["vy"] - scan_truth["vy"]) <= 0.1
                        for row in production_rows
                    ),
                })
                epoch_rows.append({
                    "label": state["label"],
                    "fits_path": state["fits_path"],
                    "reference_epoch_btjd": state["reference_epoch_btjd"],
                    "time_offset_range_days": state["time_offset_range_days"],
                    "production_candidates": production_rows,
                    "ephemeris_cache": state["ephemeris_cache"],
                    "ephemeris_step_hours": state["ephemeris_step_hours"],
                    "ephemeris_cache_only": state["ephemeris_cache_only"],
                })
            nonempty_rows = [row for row in epoch_rows if row["production_candidates"]]
            linked, chain_reference = [], None
            # pair-tolerant linking, matching the production re-miner: link every
            # two-epoch subset separately and pool the chains. An all-epoch product
            # would let unrelated noise detections in the cross-year epoch block the
            # mover's valid pair (Devin Review finding).
            for i in range(len(nonempty_rows)):
                for j in range(i + 1, len(nonempty_rows)):
                    pair_linked, pair_reference = link_injected_candidates([nonempty_rows[i], nonempty_rows[j]])
                    linked.extend(pair_linked)
                    if chain_reference is None:
                        chain_reference = pair_reference
            match = best_chain_match(
                linked, track["epochs"], track, rate_tolerance_deg_day=chain_rate_tolerance_deg_day,
            )
            recovered = bool(
                match is not None and match.get("physical_chain_rank") is not None
                and int(match["physical_chain_rank"]) <= int(max_chain_rank)
            )
            trial_rows.append({
                "trial_index": int(trial_index),
                "distance_au": track["distance_au"],
                "first_pixel": track["first_pixel"],
                "epochs": track["epochs"],
                "per_epoch": per_epoch_matches,
                "chain_count": len(linked),
                "physical_chain_count": int(sum(row["physical_distance"] for row in linked)),
                "chain_match": match,
                "linked_chains_debug": [{
                    "epoch_positions": {k: {"x": round(v["x"], 2), "y": round(v["y"], 2)} for k, v in ch["epoch_positions"].items()},
                    "heliocentric_rate_xi_deg_day": ch.get("heliocentric_rate_xi_deg_day"),
                    "heliocentric_rate_eta_deg_day": ch.get("heliocentric_rate_eta_deg_day"),
                    "distance_au": ch.get("distance_au"),
                    "chi2": ch.get("chi2"),
                    "physical_chain_rank": ch.get("physical_chain_rank"),
                } for ch in linked[:5]],
                "recovered": recovered,
                "chain_tangent_reference": chain_reference,
            })
            print(f"flux{flux} trial{trial_index}: recovered={recovered} chains={len(linked)}", flush=True)
        flux_rows.append({
            "flux": float(flux),
            "count": len(trial_rows),
            "recovered": int(sum(row["recovered"] for row in trial_rows)),
            "recovery_fraction": float(np.mean([row["recovered"] for row in trial_rows])) if trial_rows else None,
            "trials": trial_rows,
        })
    return {
        "flux_summary": {
            str(row["flux"]): {key: row[key] for key in ("count", "recovered", "recovery_fraction")}
            for row in flux_rows
        },
        "fluxes": flux_rows,
        "elapsed_seconds": float(time.time() - started),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--field", required=True)
    parser.add_argument("--random-trials", type=int, default=2)
    parser.add_argument("--random-seed", type=int, default=17)
    parser.add_argument("--flux", type=float, action="append", default=None)
    parser.add_argument("--margin", type=int, default=8)
    parser.add_argument("--min-coverage", type=float, default=0.9)
    parser.add_argument("--anchor-epoch", default=None,
                        help="epoch label to anchor track sampling in (positions/velocities are "
                        "sampled in this epoch's cutout); default first epoch. Use the first epoch "
                        "of the consecutive pair for pair-chainable geometry.")
    parser.add_argument("--min-epochs-covered", type=int, default=None,
                        help="epochs that must individually meet min-coverage; default all. "
                        "Use 2 for pair-chainable geometry (cross-year epoch out of cutout).")
    parser.add_argument("--max-chain-rank", type=int, default=10)
    parser.add_argument("--chain-rate-tolerance-deg-day", type=float, default=0.0004)
    parser.add_argument("--geometry-only", action="store_true")
    parser.add_argument("--geometry-samples", type=int, default=100)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    fields = [field for field in config.fields if field.label == args.field]
    if len(fields) != 1:
        raise ValueError(f"config must contain exactly one field named {args.field}")
    field = fields[0]
    states, tangent_reference = load_field_states(config, field, use_gpu=not args.cpu)
    if args.anchor_epoch:
        anchors = [i for i, s in enumerate(states) if s["label"] == args.anchor_epoch]
        if len(anchors) != 1:
            raise ValueError(f"anchor epoch {args.anchor_epoch} not found among {[s['label'] for s in states]}")
        states = [states[anchors[0]]] + [s for i, s in enumerate(states) if i != anchors[0]]
    if args.geometry_only:
        result = {
            "flux_summary": {},
            "geometry": geometric_track_statistics(
                states, tangent_reference, args.geometry_samples, args.random_seed, args.margin,
                min_coverage=args.min_coverage,
            ),
            "elapsed_seconds": 0.0,
        }
    else:
        tracks = generate_physical_tracks(
            states, tangent_reference, args.random_trials, args.random_seed, args.margin,
            min_coverage=args.min_coverage, min_epochs_covered=args.min_epochs_covered,
        )
        fluxes = list(args.flux or config.injection.fluxes)
        result = run_cross_epoch_injection(
            states, tangent_reference, tracks, fluxes, use_gpu=not args.cpu, max_chain_rank=args.max_chain_rank,
            chain_rate_tolerance_deg_day=args.chain_rate_tolerance_deg_day,
        )
    result = blind_search.json_ready({
        "schema": SCHEMA,
        "mode": "synthetic end-to-end physical-object injection through per-epoch production scan settings, consistency filtering, and chain fitting; diagnostic only, not production evidence",
        "field": field.label,
        "epoch_labels": [state["label"] for state in states],
        "tangent_reference": tangent_reference,
        "random_trials": None if args.geometry_only else int(args.random_trials),
        "geometry_samples": int(args.geometry_samples) if args.geometry_only else None,
        "random_seed": int(args.random_seed),
        "max_chain_rank": int(args.max_chain_rank),
        "chain_rate_tolerance_deg_day": float(args.chain_rate_tolerance_deg_day),
        "limitations": [
            "static Gaia/ePSF coefficients remain frozen at null-image values within each epoch",
            "the chain model uses sector-mean observer derivatives while injected objects follow exact within-sector TESS ephemeris paths, so model mismatch is part of the measured end-to-end completeness",
            "chain recovery requires agreement in both epoch positions and fitted heliocentric rates within explicit diagnostic tolerances; those tolerances are sensitivity parameters, not calibrated false-alarm probabilities",
            "sampled scan-grid velocity values are interpreted as instantaneous physical reference velocities; scan-fit effective linear velocities can differ, and that mismatch is part of the measured recovery",
            "distances are inferred from scan-domain apparent speeds with the circular-opposition scan approximation; this is a scan-model injection population, not a full physical orbital population",
            "injected scan artifacts are evaluated in memory and are not cryptographic production scan/FITS lineage artifacts",
        ],
        **result,
    })
    out = args.out or (field_root(config, field) / "chain-injection" / "cross-epoch-injection-metrics.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out), "flux_summary": result["flux_summary"]}, separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
