"""Conditional physical-object injection through the moving-followup scan/link loop.

The harness injects zero-radial two-body physical tracks near the TNO-2
followup hypothesis into the real sector-19 discovery image and the real
multi-window followup image backgrounds. It scans those injected images with
production settings and evaluates whether the production scan-state linker
recovers the same object.  Truth is used only to score injected trials, never
to rank scan or link candidates.
"""
import argparse
import copy
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import blind_search
import moving_followup as mf
from cross_tile_followup import DetectorTile, assemble_union, prepare_union_likelihood, read_tile_lineage
from curve_injection_recovery import (
    ScanArgs,
    best_injection_match,
    exact_context,
    pixel_integrated_gaussian,
    reconstruct_static_models,
    reconstruction_settings,
    scan_residuals,
)
from cross_epoch_injection_recovery import centers_coverage_fraction, tangent_rate_from_pixel_velocity
from gaia_pilot import load_residuals, quality_bins
from matched_filter_scan import prepare_matched_filter_frames, run_exact_scan, summarize_matched_scan
from moving_followup_execution_validation import load_ephemeris_from_scan_caches
from moving_followup_link import (
    deduplicate_window_candidates,
    production_candidates,
    score_multiepoch_candidates,
    validate_scan_fits_lineage,
    sha256_file,
)
from moving_followup_link_validation import validate_acquisition_lineage
from orbit_fit import dense_two_body_span, ra_dec

EXPERIMENT = Path(__file__).resolve().parent
DISCOVERY_FITS = EXPERIMENT / "sector19" / "tess-s0019-1-4_79.000000_39.000000_85x85_astrocut.fits"
DISCOVERY_SCAN = EXPERIMENT / "matched-filter-scan-metrics-s19.json"
PLAN = EXPERIMENT / "moving-followup-plan-tno2-validation.json"
CHAIN = EXPERIMENT / "production-chain-validation-metrics.json"
MANIFEST = EXPERIMENT / "moving-followup-execution" / "moving-followup-execution-manifest.json"
OUT = EXPERIMENT / "moving-followup-injection-validation.json"


def load_scan_state(fits_path, metrics_path, workdir, label, epoch_label, window_index=None,
                    gaia_cache_name="gaia-cache.ecsv", bind_cadences=False):
    scan_metrics = json.loads(Path(metrics_path).read_text())
    validate_scan_fits_lineage(scan_metrics, fits_path)
    settings = reconstruction_settings(metrics_path)
    source, wcs, _, residuals, coefficients = load_residuals(
        fits_path, Path(workdir) / gaia_cache_name, Path(workdir) / "gaia-residual-cache.npz",
        bin_hours=settings["bin_hours"], epsf_solver=settings["epsf_solver"],
    )
    use_bins, _ = quality_bins(residuals, coefficients, background_sigma=settings["background_outlier_sigma"])
    tm = source.time[use_bins]
    raw_flux = source.flux[use_bins].astype(np.float64)
    static_models = reconstruct_static_models(source, coefficients)[use_bins].astype(np.float64)
    _, null_inverse_variance, null_weights, _, _ = prepare_matched_filter_frames(
        raw_flux - static_models, tm, filter_sigma=settings["filter_sigma"],
    )
    context = exact_context(
        wcs, raw_flux.shape[1:], tm, null_weights, Path(workdir) / "tess-ephemeris-cache",
        cache_only=True, velocity_step=settings["velocity_step"],
        reference_epoch=float(scan_metrics["reference_epoch_btjd"]),
        min_speed=settings["min_speed"], max_speed=settings["max_speed"],
        parallactic_cone_deg=settings["parallactic_cone_deg"],
        ephemeris_step_hours=settings["ephemeris_step_hours"],
        oriented_velocity_grid=settings["oriented_velocity_grid"],
    )
    if settings["noise_scale_factor"] is None:
        raise ValueError(f"{metrics_path}: scan metrics lack noise_calibration.noise_scale_factor")
    lineage = {}
    if bind_cadences:
        detector, origin_xy, groups = read_tile_lineage(
            fits_path, settings["bin_hours"], use_bins, tm,
        )
        lineage = {"detector": detector, "origin_xy": origin_xy, "cadence_groups": groups}
    return {
        **lineage,
        "label": label,
        "epoch_label": epoch_label,
        "window_index": window_index,
        "fits_path": Path(fits_path),
        "metrics_path": Path(metrics_path),
        "scan_metrics": scan_metrics,
        "settings": settings,
        "wcs": wcs,
        "reference_epoch_btjd": float(scan_metrics["reference_epoch_btjd"]),
        "raw_flux": raw_flux,
        "static_models": static_models,
        "tm": tm,
        "context": context,
        "null_inverse_variance": null_inverse_variance,
        "noise_scale_factor": float(settings["noise_scale_factor"]),
    }


def validate_manifest_scan_row(scan_row, metrics_path):
    actual = sha256_file(metrics_path)
    expected = scan_row.get("scan_metrics_sha256")
    if actual != expected:
        raise ValueError(f"execution scan metrics hash does not match manifest row: {metrics_path}")
    return actual


def _load_followup_state(job):
    acquisition, plan, scan_row, bind_cadences = job
    label = scan_row["epoch_label"]
    window_index = int(scan_row["window_index"])
    metrics_path = Path(scan_row["scan_metrics_path"])
    workdir = metrics_path.resolve().parent.parent
    validate_manifest_scan_row(scan_row, metrics_path)
    scan_metrics = json.loads(metrics_path.read_text())
    validate_acquisition_lineage(
        acquisition, plan, scan_metrics, acquisition["fits_path"], label, window_index,
    )
    if label not in ("s59", "s73") or int(scan_metrics["sector"]) != int(label[1:]):
        raise ValueError("followup window belongs to a different observation epoch")
    return load_scan_state(
        acquisition["fits_path"], metrics_path, workdir,
        f"{label}-window{window_index}", label, window_index=window_index, bind_cadences=bind_cadences,
    )


def load_states(plan_path=PLAN, manifest_path=MANIFEST, discovery_fits=DISCOVERY_FITS,
                discovery_scan=DISCOVERY_SCAN, discovery_workdir=EXPERIMENT, bind_cadences=False):
    plan = json.loads(plan_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("plan_sha256") != sha256_file(plan_path):
        raise ValueError("moving-followup execution manifest does not match the current plan artifact")
    acquisitions = {
        (row["epoch_label"], int(row["window_index"])): row
        for row in manifest["acquisitions"]
    }
    scan_rows = sorted(manifest["scans"], key=lambda row: (row["epoch_label"], int(row["window_index"])))
    keys = [(row["epoch_label"], int(row["window_index"])) for row in scan_rows]
    expected_keys = {
        (label, int(window["window_index"]))
        for label, epoch in plan["epochs"].items() for window in epoch["windows"]
    }
    if (set(keys) != expected_keys or len(keys) != len(expected_keys)
            or set(acquisitions) != expected_keys or len(manifest["acquisitions"]) != len(expected_keys)):
        raise ValueError("execution manifest does not contain exactly the planned followup windows")
    if plan["scan_metrics_sha256"]["s19"] != sha256_file(discovery_scan):
        raise ValueError("discovery scan must match the followup plan")
    discovery_metrics = json.loads(discovery_scan.read_text())
    if (plan["discovery_fits_sha256"] != discovery_metrics.get("fits_sha256")
            or int(discovery_metrics["sector"]) != 19):
        raise ValueError("discovery FITS lineage does not match the Sector 19 followup plan")
    jobs = [
        (acquisitions[(row["epoch_label"], int(row["window_index"]))], plan, row, bind_cadences)
        for row in scan_rows
    ]
    with ProcessPoolExecutor(max_workers=min(6, len(jobs) + 1)) as executor:
        discovery_future = executor.submit(
            load_scan_state, discovery_fits, discovery_scan, discovery_workdir, "s19", "s19",
            None, "gaia-dr3-cache.ecsv",
        )
        followup = list(executor.map(_load_followup_state, jobs))
        discovery = discovery_future.result()
    return plan, manifest, [discovery, *followup]


def uncalibrated_candidate_rows(summary, limit=None):
    rows = []
    candidates = summary["clustered_candidates"]
    if limit is not None:
        candidates = candidates[:int(limit)]
    for candidate in candidates:
        rows.append({
            "rank": int(candidate["rank"]),
            "x": int(candidate["x"]),
            "y": int(candidate["y"]),
            "vx": float(candidate["vx"]),
            "vy": float(candidate["vy"]),
            "raw_matched_filter_snr": float(candidate["raw_matched_filter_snr"]),
            "calibrated_matched_filter_snr": None,
            "paper_consistency": None,
            "paper_consistency_passed": False,
        })
    return rows


def center_positive_mask(inverse_variance, centers_x, centers_y, shape):
    ny, nx = shape
    inverse_variance = np.asarray(inverse_variance, dtype=float)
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
    return positive


def matched_path_value(numerator, inverse_variance, weights, context, x, y, vx, vy):
    velocity_index = int(np.argmin((context["vxs"] - vx)**2 + (context["vys"] - vy)**2))
    grid_vx = float(context["vxs"][velocity_index])
    grid_vy = float(context["vys"][velocity_index])
    tau = np.asarray(context["tau"], dtype=float)
    dx = context["dx_offsets"][:, velocity_index]
    dy = context["dy_offsets"][:, velocity_index]
    nt, ny, nx = numerator.shape
    num_sum = 0.0
    iv_sum = 0.0
    coverage = 0.0
    total_weight = float(np.sum(weights))
    for i in range(nt):
        sx = float(x) + grid_vx * float(tau[i]) + float(dx[i])
        sy = float(y) + grid_vy * float(tau[i]) + float(dy[i])
        x0 = int(np.floor(sx))
        y0 = int(np.floor(sy))
        if x0 < 0 or y0 < 0 or x0 + 1 >= nx or y0 + 1 >= ny:
            continue
        fx = sx - x0
        fy = sy - y0
        def bilinear(arr):
            return (
                (1.0 - fx) * (1.0 - fy) * arr[i, y0, x0]
                + fx * (1.0 - fy) * arr[i, y0, x0 + 1]
                + (1.0 - fx) * fy * arr[i, y0 + 1, x0]
                + fx * fy * arr[i, y0 + 1, x0 + 1]
            )
        iv_frame = float(bilinear(inverse_variance))
        if iv_frame > 0.0:
            coverage += float(weights[i])
            num_sum += float(bilinear(numerator))
            iv_sum += iv_frame
    if iv_sum <= 0.0:
        return {
            "raw_matched_filter_snr": None,
            "mean_amplitude": None,
            "coverage_fraction": 0.0,
            "grid_vx": grid_vx,
            "grid_vy": grid_vy,
        }
    return {
        "raw_matched_filter_snr": float(num_sum / np.sqrt(iv_sum)),
        "mean_amplitude": float(num_sum / iv_sum),
        "coverage_fraction": float(coverage / total_weight),
        "grid_vx": grid_vx,
        "grid_vy": grid_vy,
    }


def injection_peak_flux(shape, centers_x, centers_y, total_flux, sigma_pix=0.8):
    """Exact peak of the separable pixel-integrated injection inside a finite frame."""
    from scipy.special import erf

    ny, nx = shape
    centers_x = np.asarray(centers_x, dtype=float)
    centers_y = np.asarray(centers_y, dtype=float)
    scale = np.sqrt(2.0) * float(sigma_pix)
    nearest_x = np.clip(np.round(centers_x), 0.0, float(nx - 1))
    nearest_y = np.clip(np.round(centers_y), 0.0, float(ny - 1))
    peak_x = 0.5 * (erf((nearest_x + 0.5 - centers_x) / scale) - erf((nearest_x - 0.5 - centers_x) / scale))
    peak_y = 0.5 * (erf((nearest_y + 0.5 - centers_y) / scale) - erf((nearest_y - 0.5 - centers_y) / scale))
    return float(np.max(float(total_flux) * peak_x * peak_y))


def scan_reference_seed(state, x, y):
    ny, nx = state["raw_flux"].shape[1:]
    margin = int(state["settings"]["margin"])
    seed_x = int(round(float(x)))
    seed_y = int(round(float(y)))
    return {
        "x": seed_x,
        "y": seed_y,
        "searched": bool(margin <= seed_x < nx - margin and margin <= seed_y < ny - margin),
    }


def annotate_correct_path_searchability(correct_path, state, x, y):
    seed = scan_reference_seed(state, x, y)
    return {
        **correct_path,
        "reference_seed_x": seed["x"],
        "reference_seed_y": seed["y"],
        "reference_seed_searched": seed["searched"],
    }


def scan_injected_state(state, track, total_flux, use_gpu=True):
    centers_x, centers_y = physical_track_centers(state, track)
    injected_residuals = state["raw_flux"] - state["static_models"]
    if total_flux != 0.0:
        injected_residuals = (
            state["raw_flux"] + pixel_integrated_gaussian(
                state["raw_flux"].shape[1:], centers_x, centers_y, float(total_flux),
            ) - state["static_models"]
        )
    injection_meta = {
        "x_range": [float(np.min(centers_x)), float(np.max(centers_x))],
        "y_range": [float(np.min(centers_y)), float(np.max(centers_y))],
        "model": "two-body heliocentric orbit plus exact TESS observer geometry",
    }
    ScanArgs.margin = int(state["settings"]["margin"])
    ScanArgs.cpu = not use_gpu
    summary, numerator, inverse_variance, weights, _ = scan_residuals(
        injected_residuals, state["tm"], state["context"], state["noise_scale_factor"],
        filter_sigma=state["settings"]["filter_sigma"],
    )
    # Random-path consistency calibration does not reorder or filter candidates
    # in the hierarchical linker. Use raw production scan ordering and mark the
    # per-window consistency as unknown/false so scan/link completeness can be
    # measured without repeating an expensive calibration that cannot affect
    # which candidates are linked.
    rows = uncalibrated_candidate_rows(summary, limit=state["settings"]["calibrate_candidates"])
    scan_metrics = copy.deepcopy(state["scan_metrics"])
    scan_metrics["post_selection_candidate_matched_calibrations"] = rows
    scan_metrics["post_selection_consistency_filtered_candidates"] = []
    scan_metrics["post_selection_consistency_filtered_count"] = 0
    scan_metrics["injected_scan_consistency_calibration"] = "not recomputed; raw scan ordering only"
    return {
        "rows": rows,
        "summary": summary,
        "scan_metrics": scan_metrics,
        "injection": injection_meta,
        "numerator": numerator,
        "inverse_variance": inverse_variance,
        "weights": weights,
    }


def build_followup_union(states, track=None, flux=0.0):
    """Keep the acquired footprint fixed; only injections may use track truth."""
    tiles = []
    for state in states:
        residuals = state["raw_flux"] - state["static_models"]
        if flux != 0.0:
            cx, cy = physical_track_centers(state, track)
            residuals += pixel_integrated_gaussian(residuals.shape[1:], cx, cy, flux)
        tiles.append(DetectorTile(
            key=state["label"], detector=state["detector"], origin_xy=state["origin_xy"],
            wcs=state["wcs"], cadence_groups=state["cadence_groups"], times=state["tm"],
            residuals=residuals,
        ))
    # Let reference seeds reach the acquired edges and just outside the
    # bounding box. Only the coverage along each full path qualifies it.
    return assemble_union(tiles, padding=8)


def prepare_followup_union_state(states, ephemeris):
    if not states:
        raise ValueError("no cutouts for the requested followup epoch")
    base = states[0]
    settings = {**base["settings"], "margin": 1}
    keys = ("bin_hours", "filter_sigma", "velocity_step", "min_speed", "max_speed",
            "parallactic_cone_deg", "ephemeris_step_hours", "oriented_velocity_grid",
            "calibrate_candidates")
    if any(any(tile["settings"][key] != settings[key] for key in keys) for tile in states):
        raise ValueError("same-epoch tiles use different followup scan settings")
    mosaic = build_followup_union(states)
    _, null_ivar, weights, _ = prepare_union_likelihood(
        mosaic.residuals, mosaic.times, settings["filter_sigma"],
    )
    context = exact_context(
        mosaic.wcs, mosaic.residuals.shape[1:], mosaic.times, weights, None,
        reference_epoch=base["reference_epoch_btjd"],
        observer_position_at=ephemeris.position_equatorial,
        **{key: settings[key] for key in ("velocity_step", "min_speed", "max_speed",
            "parallactic_cone_deg", "ephemeris_step_hours", "oriented_velocity_grid")},
    )
    metrics = {
        "mode": "experimental detector-union followup; no production significance",
        "reference_epoch_btjd": context["reference_epoch"],
        "exact_observer_path": context["observer_path"].summary,
        "pixel_scale_deg": blind_search.pixel_scale_deg(mosaic.wcs, mosaic.residuals.shape[1:]),
        "cutout_shape": list(mosaic.residuals.shape[1:]),
        "time_offset_range_days": [float(context["tau"].min()), float(context["tau"].max())],
    }
    return {
        "label": base["epoch_label"] + "-union", "epoch_label": base["epoch_label"],
        "window_index": None, "settings": settings, "wcs": mosaic.wcs, "tm": mosaic.times,
        "cadence_groups": mosaic.cadence_groups,
        "tess_ephemeris": ephemeris, "reference_epoch_btjd": context["reference_epoch"],
        "context": context, "scan_metrics": metrics, "null_inverse_variance": null_ivar,
    }


def scan_followup_union(states, union_state, track=None, flux=0.0, use_gpu=True):
    mosaic = build_followup_union(states, track, flux)
    if mosaic.cadence_groups != union_state["cadence_groups"] or not np.array_equal(mosaic.times, union_state["tm"]):
        raise ValueError("union cadence grid changed after null preparation")
    settings = union_state["settings"]
    numerator, ivar, weights, _ = prepare_union_likelihood(
        mosaic.residuals, mosaic.times, settings["filter_sigma"],
    )
    context = union_state["context"]
    n_pixels = int(np.prod(mosaic.residuals.shape[1:]))
    chunk_size = max(1, min(128, 2_000_000 // n_pixels))
    options = argparse.Namespace(cpu=not use_gpu, margin=settings["margin"], gpu_chunk_size=chunk_size)
    scanned = run_exact_scan(
        numerator, ivar, weights, context["tau"], context["vxs"], context["vys"],
        context["dx_offsets"], context["dy_offsets"], options,
    )
    summary = summarize_matched_scan(scanned, context["vxs"], context["vys"], context["domain"])
    rows = uncalibrated_candidate_rows(summary, limit=settings["calibrate_candidates"])
    return rows, summary


def annotate_candidates(rows, state, scan_metrics, tangent_reference):
    annotated = []
    for candidate in rows:
        ra, dec = state["wcs"].pixel_to_world_values(float(candidate["x"]), float(candidate["y"]))
        vxi, veta = tangent_rate_from_pixel_velocity(
            state["wcs"], candidate["x"], candidate["y"], candidate["vx"], candidate["vy"], tangent_reference["dec_deg"],
        )
        annotated.append({
            **candidate,
            "ra_deg": float(ra),
            "dec_deg": float(dec),
            "tangent_rate_deg_day": [float(vxi), float(veta)],
            "epoch_label": state["epoch_label"],
            "window_index": state.get("window_index"),
            "scan_metrics_object": scan_metrics,
            "wcs_object": state["wcs"],
        })
    return annotated


def generate_tracks(discovery_state, ephemeris, tangent_reference, rho_grid, count, seed,
                    position_sigma_px=5.0, velocity_sigma_px_day=0.02):
    """Generate zero-radial two-body physical tracks near the TNO-2 detection.

    The scan inversion is used only to convert a scan detection into an initial
    angular state; the injected object then follows solar gravity rather than
    the linker's linear heliocentric approximation.
    """
    rng = np.random.default_rng(int(seed))
    base = next(row for row in production_candidates(discovery_state["scan_metrics"]) if int(row["rank"]) == 1)
    tracks = []
    for trial_index in range(int(count)):
        detection = {
            "x": float(base["x"] + rng.normal(0.0, position_sigma_px)),
            "y": float(base["y"] + rng.normal(0.0, position_sigma_px)),
            "vx": float(base["vx"] + rng.normal(0.0, velocity_sigma_px_day)),
            "vy": float(base["vy"] + rng.normal(0.0, velocity_sigma_px_day)),
        }
        rho = float(rng.uniform(min(rho_grid), max(rho_grid)))
        scan_truth = mf.scan_truth_from_detection(
            detection, discovery_state["scan_metrics"], discovery_state["wcs"], ephemeris, tangent_reference,
            distance_au=rho,
        )
        position0, velocity0, circular_meta = mf.circular_orbit_state_from_truth(
            scan_truth, discovery_state["wcs"], detection["x"], detection["y"], ephemeris,
        )
        tracks.append({
            "trial_index": int(trial_index),
            "discovery_injection": detection,
            "model": "zero-radial two-body heliocentric orbit",
            "reference_epoch_btjd": float(scan_truth["reference_epoch_btjd"]),
            "distance_au": float(rho),
            "scan_inversion": scan_truth["scan_inversion"],
            "initial_heliocentric_position_au": [float(value) for value in position0],
            "initial_heliocentric_velocity_au_day": [float(value) for value in velocity0],
            "circular_orbit_initialization": circular_meta,
        })
    return tracks


def prepare_track_orbits(tracks, states):
    all_dt = np.concatenate([
        np.asarray(state["tm"], dtype=float) - float(tracks[0]["reference_epoch_btjd"])
        for state in states
    ]) if tracks else np.array([0.0])
    dt_min = float(np.min(all_dt))
    dt_max = float(np.max(all_dt))
    for track in tracks:
        track["_orbit_dense"] = dense_two_body_span(
            track["initial_heliocentric_position_au"],
            track["initial_heliocentric_velocity_au_day"],
            dt_min, dt_max,
        )


def physical_track_centers(state, track):
    dt = np.asarray(state["tm"], dtype=float) - float(track["reference_epoch_btjd"])
    positions = np.array([track["_orbit_dense"](float(value))[:3] for value in dt], dtype=float)
    jd = np.asarray(state["tm"], dtype=float) + 2457000.0
    observers = np.array([state["tess_ephemeris"].position_equatorial(float(value)) for value in jd], dtype=float)
    geocentric = positions - observers
    unit = geocentric / np.linalg.norm(geocentric, axis=1)[:, None]
    ra = np.degrees(np.arctan2(unit[:, 1], unit[:, 0])) % 360.0
    dec = np.degrees(np.arcsin(np.clip(unit[:, 2], -1.0, 1.0)))
    centers_x, centers_y = state["wcs"].world_to_pixel_values(ra, dec)
    return np.asarray(centers_x, dtype=float), np.asarray(centers_y, dtype=float)


def propagate_physical_at_epoch(track, state, reference_epoch_btjd):
    dt = float(reference_epoch_btjd) - float(track["reference_epoch_btjd"])
    position = track["_orbit_dense"](float(dt))[:3]
    observer = np.asarray(state["tess_ephemeris"].position_equatorial(float(reference_epoch_btjd) + 2457000.0), dtype=float)
    geocentric = position - observer
    unit = geocentric / np.linalg.norm(geocentric)
    ra, dec = ra_dec(unit)
    x, y = state["wcs"].world_to_pixel_values(ra, dec)
    return {"x": float(x), "y": float(y), "ra_deg": float(ra), "dec_deg": float(dec)}


def expected_physical_scan_trial(state, track):
    centers_x, centers_y = physical_track_centers(state, track)
    tau = np.asarray(state["context"]["tau"], dtype=float)
    weights = np.asarray(state["context"]["weights"], dtype=float)
    positive = center_positive_mask(
        state["null_inverse_variance"], centers_x, centers_y, state["null_inverse_variance"].shape[1:],
    )
    fit_weights = weights * positive.astype(float)
    if np.sum(fit_weights) <= 0.0:
        fit_weights = weights
    dx, dy = state["context"]["observer_path"].trial_offsets(tau, np.array([track["distance_au"]], dtype=float))
    design = np.column_stack([np.ones(len(tau), dtype=float), tau])
    root_weights = np.sqrt(fit_weights / np.sum(fit_weights))
    x_residual = centers_x - dx[:, 0]
    y_residual = centers_y - dy[:, 0]
    x0, vx = np.linalg.lstsq(design * root_weights[:, None], x_residual * root_weights, rcond=None)[0]
    y0, vy = np.linalg.lstsq(design * root_weights[:, None], y_residual * root_weights, rcond=None)[0]
    return {
        "x": float(x0), "y": float(y0), "vx": float(vx), "vy": float(vy),
        "model": "spatial-coverage-weighted linear fit of a two-body physical track after subtracting the scan tabulated parallax residual at the injected distance",
    }


def track_window_coverage(state, track):
    centers_x, centers_y = physical_track_centers(state, track)
    coverage = centers_coverage_fraction(
        state["null_inverse_variance"], state["context"]["weights"], centers_x, centers_y,
        state["raw_flux"].shape[1:],
    )
    prediction = propagate_physical_at_epoch(track, state, state["reference_epoch_btjd"])
    return coverage, prediction, [float(np.min(centers_x)), float(np.max(centers_x))], [float(np.min(centers_y)), float(np.max(centers_y))]


def best_position_match(candidates, truth, position_tolerance=2.0):
    rows = []
    for candidate in candidates:
        position_error = float(np.hypot(candidate["x"] - truth["x"], candidate["y"] - truth["y"]))
        velocity_error = float(np.hypot(candidate["vx"] - truth["vx"], candidate["vy"] - truth["vy"]))
        rows.append({**candidate, "position_error_px": position_error, "velocity_error_px_per_day": velocity_error})
    valid = [row for row in rows if row["position_error_px"] <= float(position_tolerance)]
    if not valid:
        return None
    return min(valid, key=lambda row: (row["position_error_px"], row["rank"]))


def compact_candidate(row):
    if row is None:
        return None
    keys = (
        "rank", "x", "y", "vx", "vy", "raw_matched_filter_snr", "z",
        "weighted_mean", "coverage_fraction",
        "position_error_px", "velocity_error_px_per_day", "window_index",
    )
    return {key: row[key] for key in keys if key in row}


def assess_chain_against_track(chain, discovery_candidate, discovery_scan_truth, track, followup_states):
    discovery_position_error = float(np.hypot(
        discovery_candidate["x"] - discovery_scan_truth["x"],
        discovery_candidate["y"] - discovery_scan_truth["y"],
    ))
    discovery_velocity_error = float(np.hypot(
        discovery_candidate["vx"] - discovery_scan_truth["vx"],
        discovery_candidate["vy"] - discovery_scan_truth["vy"],
    ))
    correct = discovery_position_error <= 2.0 and discovery_velocity_error <= 0.1
    position_correct = discovery_position_error <= 2.0
    epoch_position_errors = {}
    epoch_velocity_errors = {}
    selected = {}
    for label, match in chain["epoch_matches"].items():
        selected_candidate = match["candidate"]
        state = next(
            row for row in followup_states
            if row["epoch_label"] == label and row["window_index"] == selected_candidate["window_index"]
        )
        prediction = propagate_physical_at_epoch(track, state, state["reference_epoch_btjd"])
        position_error = float(np.hypot(selected_candidate["x"] - prediction["x"], selected_candidate["y"] - prediction["y"]))
        expected = expected_physical_scan_trial(state, track)
        velocity_error = float(np.hypot(selected_candidate["vx"] - expected["vx"], selected_candidate["vy"] - expected["vy"]))
        epoch_position_errors[label] = position_error
        epoch_velocity_errors[label] = velocity_error
        selected[label] = compact_candidate(selected_candidate)
        if position_error > 2.0:
            position_correct = False
        if position_error > 2.0 or velocity_error > 0.1:
            correct = False
    return {
        "score": float(chain["score"]),
        "distance_au": float(chain["distance_au"]),
        "correct": bool(correct),
        "position_correct": bool(position_correct),
        "discovery_position_error_px": discovery_position_error,
        "discovery_velocity_error_px_day": discovery_velocity_error,
        "epoch_position_errors_px": epoch_position_errors,
        "epoch_velocity_errors_px_day": epoch_velocity_errors,
        "selected": selected,
    }


def public_trial_metadata(track):
    return {
        "trial_index": track["trial_index"],
        "distance_au": track["distance_au"],
        "discovery_injection": track["discovery_injection"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--flux", type=float, action="append", default=None)
    parser.add_argument("--position-sigma-px", type=float, default=5.0)
    parser.add_argument("--velocity-sigma-px-day", type=float, default=0.02)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--discovery-fits", type=Path, default=DISCOVERY_FITS)
    parser.add_argument("--discovery-scan", type=Path, default=DISCOVERY_SCAN)
    parser.add_argument("--discovery-workdir", type=Path, default=EXPERIMENT)
    parser.add_argument("--followup-search", choices=("per-window", "cross-tile"),
                        help="comparison modes scan the same full footprint, without injection-truth window selection")
    parser.add_argument("--followup-candidate-limit", type=int, default=10,
                        help="same epoch-level candidate budget for both comparison modes")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    custom = (args.plan, args.manifest, args.discovery_fits, args.discovery_scan, args.discovery_workdir)
    defaults = (PLAN, MANIFEST, DISCOVERY_FITS, DISCOVERY_SCAN, EXPERIMENT)
    if (args.followup_search or custom != defaults) and (args.out is None or args.out.resolve() == OUT.resolve()):
        parser.error("use a separate --out for a comparison mode or custom inputs")
    if args.followup_candidate_limit <= 0:
        parser.error("--followup-candidate-limit must be positive")
    args.out = args.out or OUT

    started = time.time()
    plan, _, states = load_states(*custom, bind_cadences=args.followup_search == "cross-tile")
    discovery_state = states[0]
    chain_metrics = json.loads(CHAIN.read_text())
    tangent_reference = chain_metrics["tangent_reference"]
    scan_sources = [(
        state["scan_metrics"],
        state["metrics_path"].resolve().parent.parent / "tess-ephemeris-cache" if state["epoch_label"] != "s19" else args.discovery_workdir / "tess-ephemeris-cache",
    ) for state in states]
    ephemeris = load_ephemeris_from_scan_caches(scan_sources, step_hours=3.0)
    for state in states:
        state["tess_ephemeris"] = ephemeris
    tracks = generate_tracks(
        discovery_state, ephemeris, tangent_reference, plan["rho_grid_au"], args.trials, args.seed,
        position_sigma_px=args.position_sigma_px, velocity_sigma_px_day=args.velocity_sigma_px_day,
    )
    prepare_track_orbits(tracks, states)
    followup_states = [state for state in states if state["epoch_label"] != "s19"]
    states_by_epoch = {
        label: [state for state in followup_states if state["epoch_label"] == label]
        for label in ("s59", "s73")
    }
    union_states = {
        label: prepare_followup_union_state(epoch_tiles, ephemeris)
        for label, epoch_tiles in states_by_epoch.items()
    } if args.followup_search == "cross-tile" else {}
    fluxes = list(args.flux or [0.8, 1.5])
    flux_rows = []
    use_gpu = not args.cpu
    null_union_rows = {}
    for flux in fluxes:
        trial_rows = []
        for track in tracks:
            coverages = {}
            predictions = {}
            positive_states = {}
            scan_states = {}
            injection_peaks = {}
            epoch_coverage = {}
            epoch_union_coverage = {}
            for label in ("s59", "s73"):
                rows = []
                scan_rows = []
                union_mask = None
                union_weights = None
                union_weight_total = None
                union_time_grid_exact = True
                union_started = False
                union_valid = True
                union_tm = None
                for state in [row for row in followup_states if row["epoch_label"] == label]:
                    coverage, prediction, x_range, y_range = track_window_coverage(state, track)
                    centers_x, centers_y = physical_track_centers(state, track)
                    positive_mask = center_positive_mask(
                        state["null_inverse_variance"], centers_x, centers_y, state["raw_flux"].shape[1:],
                    )
                    coverages[state["label"]] = float(coverage)
                    predictions[state["label"]] = {
                        "x": prediction["x"], "y": prediction["y"],
                        "x_range": x_range, "y_range": y_range,
                    }
                    injection_peak = injection_peak_flux(
                        state["raw_flux"].shape[1:], centers_x, centers_y, flux,
                    )
                    injection_peaks[state["label"]] = float(injection_peak)
                    if coverage > 0.0:
                        rows.append(state)
                    if coverage > 0.0 or injection_peak > abs(float(flux)) * 1e-6:
                        scan_rows.append(state)
                    weights = np.asarray(state["context"]["weights"], dtype=float)
                    if not union_started:
                        union_mask = positive_mask.copy()
                        union_weights = weights.copy()
                        union_weight_total = float(np.sum(weights))
                        union_tm = np.asarray(state["tm"], dtype=float).copy()
                        union_started = True
                    elif union_valid and len(positive_mask) == len(union_mask) and np.allclose(state["tm"], union_tm, rtol=0.0, atol=1e-8):
                        union_mask |= positive_mask
                    else:
                        union_valid = False
                        union_time_grid_exact = False
                positive_states[label] = rows
                scan_states[label] = scan_rows
                epoch_coverage[label] = {
                    "max_single_window": max((coverages[state["label"]] for state in rows), default=0.0),
                    "sum_windows_upper_bound": float(sum(coverages[state["label"]] for state in rows)),
                    "positive_window_count": len(rows),
                    "union_time_grid_exact": bool(union_time_grid_exact),
                }
                if union_valid and union_mask is not None and union_weight_total:
                    epoch_union_coverage[label] = float(np.sum(union_weights[union_mask]) / union_weight_total)
                else:
                    epoch_union_coverage[label] = None
            single_window_covered = all(
                epoch_coverage[label]["max_single_window"] >= 0.9 for label in ("s59", "s73")
            )
            geometrically_covered = all(
                (epoch_union_coverage[label] or 0.0) >= 0.9 for label in ("s59", "s73")
            )
            geometrically_possible = all(
                epoch_coverage[label]["positive_window_count"] > 0 for label in ("s59", "s73")
            )

            injected_scan = scan_injected_state(discovery_state, track, flux, use_gpu=use_gpu)
            scan_truth = expected_physical_scan_trial(discovery_state, track)
            discovery_match, _ = best_injection_match(injected_scan["rows"], scan_truth)
            scan_discovery_match, discovery_match_diagnostics = best_injection_match(
                injected_scan["summary"]["clustered_candidates"], scan_truth,
            )
            discovery_position_match = best_position_match(injected_scan["rows"], scan_truth)
            nearest_discovery_candidate = min(
                discovery_match_diagnostics,
                key=lambda row: (row["position_error_px"], row["velocity_error_px_per_day"]),
                default=None,
            )
            discovery_correct_path = annotate_correct_path_searchability(
                matched_path_value(
                    injected_scan["numerator"], injected_scan["inverse_variance"], injected_scan["weights"],
                    discovery_state["context"], int(round(scan_truth["x"])), int(round(scan_truth["y"])),
                    scan_truth["vx"], scan_truth["vy"],
                ),
                discovery_state, scan_truth["x"], scan_truth["y"],
            )
            recovered = False
            link_score = None
            discovery_detected = discovery_match is not None
            epoch_position_errors = {}
            epoch_velocity_errors = {}
            conditional_link_recovered = False
            end_to_end_recovered = False
            end_to_end_position_recovered = False
            window_scan_diagnostics = {}
            chain_assessments = []
            best_chain_assessment = None
            correct_chain_assessments = []
            best_false_chain_score = None
            best_correct_chain_score = None
            epoch_correct_detection = {"s59": False, "s73": False}
            epoch_position_detection = {"s59": False, "s73": False}
            epoch_correct_path_summary = {"s59": {}, "s73": {}}
            candidates_by_epoch = {}
            selection_states = list(union_states.values()) if union_states else followup_states
            scan_maps = {}
            wcs_maps = {}
            for label in ("s59", "s73"):
                epoch_candidates = []
                scan_maps[label] = discovery_state["scan_metrics"]
                wcs_maps[label] = discovery_state["wcs"]
                if union_states:
                    state = union_states[label]
                    if flux == 0.0 and label in null_union_rows:
                        rows = null_union_rows[label]
                    else:
                        rows, _ = scan_followup_union(states_by_epoch[label], state, track, flux, use_gpu)
                        rows = rows[:args.followup_candidate_limit]
                        if flux == 0.0:
                            null_union_rows[label] = rows
                    # Ground truth is only inspected after candidate selection.
                    truth = expected_physical_scan_trial(state, track)
                    epoch_correct_detection[label] = best_injection_match(rows, truth)[0] is not None
                    epoch_position_detection[label] = best_position_match(rows, truth) is not None
                    candidates_by_epoch[label] = annotate_candidates(
                        rows, state, state["scan_metrics"], tangent_reference,
                    )
                    continue
                for state in [row for row in followup_states if row["epoch_label"] == label]:
                    is_positive = any(state["label"] == positive["label"] for positive in scan_states.get(label, []))
                    if is_positive or args.followup_search == "per-window":
                        scanned = scan_injected_state(state, track, flux, use_gpu=use_gpu)
                        rows = scanned["rows"]
                        scan_metrics = scanned["scan_metrics"]
                        expected_window = expected_physical_scan_trial(state, track)
                        window_match, window_match_diagnostics = best_injection_match(
                            scanned["summary"]["clustered_candidates"], expected_window,
                        )
                        production_window_match, _ = best_injection_match(rows, expected_window)
                        production_position_match = best_position_match(rows, expected_window)
                        nearest_window_candidate = min(
                            window_match_diagnostics,
                            key=lambda row: (row["position_error_px"], row["velocity_error_px_per_day"]),
                            default=None,
                        )
                        correct_path = annotate_correct_path_searchability(
                            matched_path_value(
                                scanned["numerator"], scanned["inverse_variance"], scanned["weights"],
                                state["context"], int(round(expected_window["x"])), int(round(expected_window["y"])),
                                expected_window["vx"], expected_window["vy"],
                            ),
                            state, expected_window["x"], expected_window["y"],
                        )
                        window_scan_diagnostics[state["label"]] = {
                            "coverage": coverages[state["label"]],
                            "expected_scan_trial": expected_window,
                            "detected_in_scan": window_match is not None,
                            "detected_in_production_candidates": production_window_match is not None,
                            "match": compact_candidate(window_match),
                            "production_match": compact_candidate(production_window_match),
                            "production_position_match": compact_candidate(production_position_match),
                            "nearest_candidate": compact_candidate(nearest_window_candidate),
                            "correct_path": correct_path,
                        }
                        if production_window_match is not None:
                            epoch_correct_detection[label] = True
                        if production_position_match is not None:
                            epoch_position_detection[label] = True
                        correct_snr = correct_path["raw_matched_filter_snr"]
                        epoch_correct_path_summary[label][state["label"]] = {
                            "coverage": correct_path["coverage_fraction"],
                            "raw_matched_filter_snr": correct_snr,
                            "reference_seed_x": correct_path["reference_seed_x"],
                            "reference_seed_y": correct_path["reference_seed_y"],
                            "reference_seed_searched": correct_path["reference_seed_searched"],
                            "production_detected": production_window_match is not None,
                            "production_position_detected": production_position_match is not None,
                        }
                    else:
                        rows = production_candidates(state["scan_metrics"], require_consistency=False)
                        scan_metrics = state["scan_metrics"]
                    epoch_candidates.extend(annotate_candidates(rows, state, scan_metrics, tangent_reference))
                candidates_by_epoch[label] = deduplicate_window_candidates(epoch_candidates)
                if args.followup_search == "per-window":
                    candidates_by_epoch[label] = candidates_by_epoch[label][:args.followup_candidate_limit]
                    truth_by_window = {
                        state["window_index"]: expected_physical_scan_trial(state, track)
                        for state in states_by_epoch[label]
                    }
                    epoch_correct_detection[label] = any(
                        best_injection_match([row], truth_by_window[row["window_index"]])[0] is not None
                        for row in candidates_by_epoch[label]
                    )
                    epoch_position_detection[label] = any(
                        best_position_match([row], truth_by_window[row["window_index"]]) is not None
                        for row in candidates_by_epoch[label]
                    )

            for discovery_candidate in injected_scan["rows"]:
                try:
                    chain = score_multiepoch_candidates(
                        discovery_candidate, injected_scan["scan_metrics"], discovery_state["wcs"],
                        candidates_by_epoch, scan_maps, wcs_maps,
                        ephemeris, tangent_reference, plan["rho_grid_au"],
                    )
                    assessment = assess_chain_against_track(
                        chain, discovery_candidate, scan_truth, track, selection_states,
                    )
                    assessment["discovery_candidate"] = compact_candidate(discovery_candidate)
                    chain_assessments.append(assessment)
                except (ValueError, StopIteration) as exc:
                    chain_assessments.append({
                        "discovery_candidate": compact_candidate(discovery_candidate),
                        "error": str(exc),
                        "correct": False,
                    })
            scored = [row for row in chain_assessments if "score" in row]
            if scored:
                best_chain_assessment = min(scored, key=lambda row: row["score"])
                correct_chain_assessments = [row for row in scored if row["correct"]]
                false_scores = [row["score"] for row in scored if not row["correct"]]
                correct_scores = [row["score"] for row in correct_chain_assessments]
                best_false_chain_score = min(false_scores) if false_scores else None
                best_correct_chain_score = min(correct_scores) if correct_scores else None
                end_to_end_recovered = bool(best_chain_assessment["correct"])
                end_to_end_position_recovered = bool(best_chain_assessment.get("position_correct"))
                matched_rank = int(discovery_match["rank"]) if discovery_match is not None else None
                conditional = next(
                    (row for row in scored if int((row.get("discovery_candidate") or {}).get("rank", -1)) == matched_rank),
                    None,
                ) if matched_rank is not None else None
                if conditional is not None:
                    conditional_link_recovered = bool(conditional["correct"])
                    link_score = conditional["score"]
                    epoch_position_errors = conditional["epoch_position_errors_px"]
                    epoch_velocity_errors = conditional["epoch_velocity_errors_px_day"]
            if end_to_end_recovered:
                failure_stage = "recovered"
            elif discovery_match is None:
                failure_stage = "discovery_scan"
            elif not geometrically_possible:
                failure_stage = "followup_geometry"
            elif not all(epoch_position_detection.values()):
                failure_stage = "followup_scan"
            elif not all(epoch_correct_detection.values()):
                failure_stage = "followup_velocity_measurement"
            else:
                failure_stage = "cross_epoch_link_or_selection"
            recovered = end_to_end_recovered
            trial_rows.append({
                **public_trial_metadata(track),
                "flux": float(flux),
                "geometrically_covered_at_90pct": bool(geometrically_covered),
                "single_window_covered_at_90pct": bool(single_window_covered),
                "geometrically_possible": bool(geometrically_possible),
                "epoch_coverage": epoch_coverage,
                "epoch_union_coverage": epoch_union_coverage,
                "coverage_by_window": coverages,
                "injection_peak_flux_by_window": injection_peaks,
                "positive_windows": {label: [state["label"] for state in rows] for label, rows in positive_states.items()},
                "injected_scan_windows": {label: [state["label"] for state in rows] for label, rows in scan_states.items()},
                "discovery_detected": bool(discovery_detected),
                "discovery_position_detected": discovery_position_match is not None,
                "discovery_detected_in_scan": scan_discovery_match is not None,
                "scan_discovery_match": compact_candidate(scan_discovery_match),
                "discovery_position_match": compact_candidate(discovery_position_match),
                "expected_discovery_scan_trial": scan_truth,
                "nearest_discovery_candidate": nearest_discovery_candidate,
                "discovery_correct_path": discovery_correct_path,
                "discovery_match": discovery_match,
                "link_score": link_score,
                "epoch_position_errors_px": epoch_position_errors,
                "epoch_velocity_errors_px_day": epoch_velocity_errors,
                "window_scan_diagnostics": window_scan_diagnostics,
                **({"followup_candidates": {
                    label: [{**compact_candidate(row), "ra_deg": row["ra_deg"], "dec_deg": row["dec_deg"]}
                            for row in rows]
                    for label, rows in candidates_by_epoch.items()
                }} if args.followup_search else {}),
                "chain_assessments": chain_assessments,
                "best_chain_assessment": best_chain_assessment,
                "correct_chain_count": len(correct_chain_assessments),
                "best_correct_chain_score": best_correct_chain_score,
                "best_false_chain_score": best_false_chain_score,
                "false_to_correct_chain_score_ratio": (
                    float(best_false_chain_score / best_correct_chain_score)
                    if best_false_chain_score is not None and best_correct_chain_score not in (None, 0.0) else None
                ),
                "epoch_correct_detection": epoch_correct_detection,
                "epoch_position_detection": epoch_position_detection,
                "epoch_correct_path_summary": epoch_correct_path_summary,
                "failure_stage": failure_stage,
                "conditional_link_recovered": bool(conditional_link_recovered),
                "end_to_end_recovered": bool(end_to_end_recovered),
                "end_to_end_position_recovered": bool(end_to_end_position_recovered),
                "recovered": bool(recovered),
            })
            print(f"flux{flux} trial{track['trial_index']}: recovered={recovered} covered={geometrically_covered}", flush=True)
        flux_rows.append({
            "flux": float(flux),
            "count": len(trial_rows),
            "geometrically_covered": int(sum(row["geometrically_covered_at_90pct"] for row in trial_rows)),
            "single_window_covered": int(sum(row["single_window_covered_at_90pct"] for row in trial_rows)),
            "geometrically_possible": int(sum(row["geometrically_possible"] for row in trial_rows)),
            "discovery_detected": int(sum(row["discovery_detected"] for row in trial_rows)),
            "discovery_position_detected": int(sum(row["discovery_position_detected"] for row in trial_rows)),
            "conditional_link_recovered": int(sum(row["conditional_link_recovered"] for row in trial_rows)),
            "end_to_end_recovered": int(sum(row["end_to_end_recovered"] for row in trial_rows)),
            "end_to_end_position_recovered": int(sum(row["end_to_end_position_recovered"] for row in trial_rows)),
            "recovered": int(sum(row["recovered"] for row in trial_rows)),
            "recovery_fraction": float(np.mean([row["recovered"] for row in trial_rows])) if trial_rows else None,
            "conditional_link_recovery_fraction_among_discovery_detections": (
                float(np.mean([row["conditional_link_recovered"] for row in trial_rows if row["discovery_detected"]]))
                if any(row["discovery_detected"] for row in trial_rows) else None
            ),
            "end_to_end_recovery_fraction_among_single_window_covered": (
                float(np.mean([row["recovered"] for row in trial_rows if row["single_window_covered_at_90pct"]]))
                if any(row["single_window_covered_at_90pct"] for row in trial_rows) else None
            ),
            "end_to_end_recovery_fraction_among_geometrically_covered": (
                float(np.mean([row["recovered"] for row in trial_rows if row["geometrically_covered_at_90pct"]]))
                if any(row["geometrically_covered_at_90pct"] for row in trial_rows) else None
            ),
            "failure_stage_counts": {
                stage: int(sum(row["failure_stage"] == stage for row in trial_rows))
                for stage in sorted({row["failure_stage"] for row in trial_rows})
            },
            "trials": trial_rows,
        })
    result = blind_search.json_ready({
        "schema": "astro-moving-followup-injection-validation-v1",
        "generated_by": "experiments/tess-tno2-sector19/moving_followup_injection_validation.py",
        "inputs": {
            "plan_sha256": sha256_file(args.plan),
            "manifest_sha256": sha256_file(args.manifest),
            "discovery_scan_sha256": sha256_file(args.discovery_scan),
        },
        **({"followup_search": args.followup_search,
            "followup_candidate_limit": args.followup_candidate_limit,
            "union_geometry": {label: {
                "cutout_shape": state["scan_metrics"]["cutout_shape"],
                "unique_binned_exposures": len(state["tm"]),
                "reference_epoch_btjd": state["reference_epoch_btjd"],
                "wcs": dict(state["wcs"].to_header()),
            } for label, state in union_states.items()},
            "selection_semantics": "all acquired windows, no truth-selected search regions; raw S/N is not calibrated"}
           if args.followup_search else {}),
        "trials": int(args.trials),
        "seed": int(args.seed),
        "position_sigma_px": float(args.position_sigma_px),
        "velocity_sigma_px_day": float(args.velocity_sigma_px_day),
        "flux_summary": {
            str(row["flux"]): {key: row[key] for key in ("count", "geometrically_covered", "single_window_covered", "geometrically_possible", "discovery_detected", "discovery_position_detected", "conditional_link_recovered", "end_to_end_recovered", "end_to_end_position_recovered", "recovered", "recovery_fraction", "conditional_link_recovery_fraction_among_discovery_detections", "end_to_end_recovery_fraction_among_single_window_covered", "end_to_end_recovery_fraction_among_geometrically_covered", "failure_stage_counts")}
            for row in flux_rows
        },
        "fluxes": flux_rows,
        "limitations": [
            "injection trials are a TNO-2-neighborhood conditional population with explicitly configured position/velocity scatter, not a calibrated discovery posterior or full TNO population",
            "the real TNO-2 object remains in the image backgrounds; injected trials measure detectability in that contaminated neighborhood rather than isolated-object sensitivity or a clean negative-control population",
            "the followup acquisition plan is the fixed TNO-2 regression plan; the harness measures scan/link completeness conditional on that geometry and does not yet test closed-loop per-detection response propagation or replanning",
            "scans on real backgrounds are evaluated in memory with static Gaia/ePSF coefficients frozen at null-image values; they are not immutable production detections",
            *(["cross-tile mode uses a new footprint-wide cleaning and quality weighting; compare matched backgrounds and false candidates before interpreting raw S/N or recovery metrics"]
              if args.followup_search == "cross-tile" else []),
            ("comparison modes scan all acquired cutouts, regardless of truth; --flux 0 uses the unchanged real background, not an object-free false-alarm calibration"
             if args.followup_search else
             "followup windows with neither center coverage nor edge-deposited injection flux above a 1e-6 peak-flux threshold are represented by existing null scan candidates; edge-only injections above that threshold are scanned explicitly"),
            "per-window random-path consistency calibration is not recomputed for injected scans because it does not reorder or filter candidates in the hierarchical linker; rows carry unknown/false consistency and link completeness is measured through raw production scan ordering",
            "epoch union coverage is exact only when same-epoch windows share the scan time grid, as they do in the validated moving-followup execution",
            "the production end-to-end metric uses the best-scoring truth-free chain among the top scan candidates; injected truth is used only after selection to decide correctness, while conditional link recovery additionally isolates the chain seeded by the truth-matched discovery detection",
            "injected objects follow zero-radial two-body heliocentric orbits initialized from scan angular states; this measures the linear triage linker's dynamical-curvature mismatch but is not a full n-body orbit population",
            "object light-time retardation is not included in the injection propagator; this matches the current triage scale but is not a full precision ephemeris model",
        ],
        "runtime_seconds": time.time() - started,
    })
    args.out.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    print(json.dumps({"out": str(args.out), "flux_summary": result["flux_summary"]}, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
