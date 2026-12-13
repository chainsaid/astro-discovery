"""Validate deterministic moving-followup window planning against TNO-2.

The validation uses production chain positions only after planning.  They are a
coverage scorecard, not an input to window placement.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

sys.path.insert(0, str(Path(__file__).resolve().parent))

import circular_opposition as co  # noqa: E402
import moving_followup as mf  # noqa: E402
import moving_followup_plan as plan  # noqa: E402
from tess_ephemeris import TessEphemeris  # noqa: E402
from moving_followup_link import validate_scan_fits_lineage  # noqa: E402

EPOCHS = {
    "s19": {
        "scan_metrics": "matched-filter-scan-metrics-s19.json",
        "fits": "sector19/tess-s0019-1-4_79.000000_39.000000_85x85_astrocut.fits",
    },
    "s59": {
        "scan_metrics": "matched-filter-scan-metrics-s59.json",
        "fits": "sector59/tess-s0059-1-4_82.093295_38.868677_85x85_astrocut.fits",
    },
    "s73": {
        "scan_metrics": "matched-filter-scan-metrics-s73.json",
        "fits": "sector73/tess-s0073-1-3_82.913834_38.817405_85x85_astrocut.fits",
    },
}


def load_wcs(path):
    with fits.open(path, memmap=True) as hdul:
        return WCS(hdul[2].header).celestial


def validate_response_scan_lineage(response, scan_metrics_path):
    actual = hashlib.sha256(Path(scan_metrics_path).read_bytes()).hexdigest()
    expected = response.get("scan_metrics_sha256")
    if expected != actual:
        raise ValueError("tracklet-response scan-metrics hash does not match the discovery scan artifact")
    return actual


def production_detection(scan_metrics):
    rows = scan_metrics.get("post_selection_consistency_filtered_candidates")
    if not rows:
        raise ValueError("scan metrics lack consistency-filtered candidates")
    return rows[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--coverage-sigma", type=float, default=2.0)
    parser.add_argument("--distance-coverage-sigma", type=float, default=3.0)
    parser.add_argument("--distance-samples", type=int, default=5)
    parser.add_argument("--systematic-margin-deg", type=float, default=0.0)
    parser.add_argument("--include-two-body", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--track-cutout-max-px", type=int, default=None,
                        help="plan one bounded contiguous cutout per epoch instead of legacy 85px tiles")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.track_cutout_max_px is not None and args.out is None:
        parser.error("--track-cutout-max-px requires a separate --out plan file")
    started = time.time()
    experiment = args.experiment
    scan_metrics = {
        label: json.loads((experiment / paths["scan_metrics"]).read_text())
        for label, paths in EPOCHS.items()
    }
    # Only the discovery WCS is needed.  Target-pixel conversion is not part of
    # sky-position propagation, so post-existing target cutout WCS data must not
    # be an input to planning.
    discovery_fits = experiment / EPOCHS["s19"]["fits"]
    if args.track_cutout_max_px is not None:
        validate_scan_fits_lineage(scan_metrics["s19"], discovery_fits)
    discovery_wcs = load_wcs(discovery_fits)
    response_path = experiment / "tracklet-response-tno2-validation.json"
    response = json.loads(response_path.read_text())
    validate_response_scan_lineage(response, experiment / EPOCHS["s19"]["scan_metrics"])
    refs = [metrics["reference_epoch_btjd"] for metrics in scan_metrics.values()]
    track_times = {}
    if args.track_cutout_max_px is not None:
        for label in ("s59", "s73"):
            scan = scan_metrics[label]
            start, end = (float(t) for t in scan["time_offset_range_days"])
            if not np.isfinite([start, end]).all() or not start < end:
                parser.error(f"{label} lacks a valid observing time range")
            ref = float(scan["reference_epoch_btjd"])
            track_times[label] = (ref + np.linspace(start, end, 33)).tolist()
    if track_times:
        discovery_jd = float(scan_metrics["s19"]["reference_epoch_btjd"]) + 2457000.0
        ephemeris_windows = [(discovery_jd - 1.0, discovery_jd + 1.0)]
        ephemeris_windows.extend(
            (times[0] + 2456999.0, times[-1] + 2457001.0) for times in track_times.values()
        )
    else:
        ephemeris_windows = [(min(refs) + 2457000.0 - 15.0, max(refs) + 2457000.0 + 15.0)]
    ephemeris = TessEphemeris.load_windows(
        ephemeris_windows,
        cache_dir=experiment / "tess-ephemeris-cache",
        step_hours=3.0,
        cache_only=False,
    )
    discovery = scan_metrics["s19"]
    detection = production_detection(discovery)
    path_info = discovery["exact_observer_path"]
    slope = path_info["linear_slope_px_day"]
    reference_rho = float(path_info["reference_rho_au"])
    circular = co.solve_circular_opposition(detection["vx"], detection["vy"], slope, reference_rho)
    covariance = np.asarray(response["velocity_response"]["linearized_covariance_px_day2"], dtype=float)
    circular["linearized_distance_response"] = co.circular_opposition_distance_covariance(
        circular["distance_au"], slope, reference_rho, covariance,
    )
    rho_grid = co.distance_grid(
        circular["distance_au"],
        circular["linearized_distance_response"]["distance_sigma_au"],
        coverage_sigma=args.distance_coverage_sigma,
        sample_count=args.distance_samples,
    )
    tangent_reference = {"ra_deg": float(discovery["center_ra"]), "dec_deg": float(discovery["center_dec"])}
    target_epochs = {label: scan_metrics[label]["reference_epoch_btjd"] for label in ("s59", "s73")}
    epoch_results = {}
    for label, target_epoch in target_epochs.items():
        points = []
        track_points = []
        for rho in rho_grid:
            truth = mf.scan_truth_from_detection(
                detection, discovery, discovery_wcs, ephemeris, tangent_reference, distance_au=float(rho),
            )
            linear = mf.propagate_truth_at_epoch(truth, discovery_wcs, target_epoch, ephemeris, tangent_reference)
            points.append({
                "model": "scan-corrected-linear",
                "rho_au": float(rho),
                "ra_deg": linear["ra_deg"],
                "dec_deg": linear["dec_deg"],
            })
            for epoch in track_times.get(label, ()):
                track_points.append(mf.propagate_truth_at_epoch(
                    truth, discovery_wcs, epoch, ephemeris, tangent_reference,
                ))
            if args.include_two_body:
                position0, velocity0, _ = mf.circular_orbit_state_from_truth(
                    truth, discovery_wcs, detection["x"], detection["y"], ephemeris,
                )
                orbit = mf.propagate_orbit_at_epoch(
                    position0, velocity0, truth["reference_epoch_btjd"], target_epoch, ephemeris, discovery_wcs,
                )
                points.append({
                    "model": "zero-radial-two-body-triage",
                    "rho_au": float(rho),
                    "ra_deg": orbit["ra_deg"],
                    "dec_deg": orbit["dec_deg"],
                })
                for epoch in track_times.get(label, ()):
                    track_points.append(mf.propagate_orbit_at_epoch(
                        position0, velocity0, truth["reference_epoch_btjd"], epoch, ephemeris, discovery_wcs,
                    ))
        center_rho = float(rho_grid[len(rho_grid) // 2])
        truth_center = mf.scan_truth_from_detection(
            detection, discovery, discovery_wcs, ephemeris, tangent_reference, distance_au=center_rho,
        )
        center_prediction = mf.propagate_truth_at_epoch(
            truth_center, discovery_wcs, target_epoch, ephemeris, tangent_reference,
        )
        dt = float(target_epoch) - float(discovery["reference_epoch_btjd"])
        velocity_radius = plan.velocity_envelope_radius_deg(
            covariance,
            float(discovery["pixel_scale_deg"]),
            dt,
            coverage_sigma=args.coverage_sigma,
        )
        radius = velocity_radius + float(args.systematic_margin_deg)
        cutout_size_px = 85
        pixel_scale = float(scan_metrics[label]["pixel_scale_deg"])
        ra_center, dec_center = center_prediction["ra_deg"], center_prediction["dec_deg"]
        if args.track_cutout_max_px is not None:
            try:
                planned = plan.plan_contiguous_track_window(
                    points + track_points, radius, pixel_scale, ra_center, dec_center,
                    max_size_px=args.track_cutout_max_px, border_px=int(scan_metrics[label].get("margin", 8)),
                )
            except ValueError as exc:
                parser.error(f"{label}: {exc}")
            cutout_size_px = planned["cutout_size_px"]
            planned["sampled_track_time_range_btjd"] = [track_times[label][0], track_times[label][-1]]
            planned["time_samples_per_trajectory"] = len(track_times[label])
        else:
            planned = plan.plan_tangent_windows(points, radius, cutout_size_px * pixel_scale, ra_center, dec_center)
        window_width = cutout_size_px * pixel_scale
        epoch_results[label] = {
            **planned,
            "target_epoch_btjd": float(target_epoch),
            "elapsed_days": dt,
            "window_width_deg": window_width,
            "cutout_size_px": cutout_size_px,
            "velocity_envelope_radius_deg": velocity_radius,
            "systematic_margin_deg": float(args.systematic_margin_deg),
            "prediction_points": points,
        }

    # The production chain is opened only after every window has been planned;
    # it is a coverage scorecard and cannot influence the plan above.
    chain_path = experiment / "production-chain-validation-metrics.json"
    chain_metrics = json.loads(chain_path.read_text())
    for label in target_epochs:
        planned = epoch_results[label]
        actual = chain_metrics["top_physical_chain"]["epoch_positions"][label]
        containing = [
            window["window_index"] for window in planned["windows"]
            if plan.window_contains(window, actual["ra_deg"], actual["dec_deg"])
        ]
        edge_distances = []
        for window in planned["windows"]:
            xi, eta = plan.tangent_offsets(
                actual["ra_deg"], actual["dec_deg"], window["center_ra_deg"], window["center_dec_deg"],
            )
            edge_distances.append(min(
                0.5 * float(window["width_deg"]) - abs(xi),
                0.5 * float(window["height_deg"]) - abs(eta),
            ))
        planned["production_chain_position_scorecard"] = {
            "ra_deg": float(actual["ra_deg"]),
            "dec_deg": float(actual["dec_deg"]),
            "covered_window_indices": containing,
            "covered": bool(containing),
            "maximum_edge_distance_deg": max(edge_distances) if edge_distances else None,
        }
    result = {
        "schema": "tno2-moving-followup-plan-validation-v1",
        "generated_by": "experiments/tess-tno2-sector19/moving_followup_plan_validation.py",
        "scan_metrics_sha256": {
            label: hashlib.sha256((experiment / paths["scan_metrics"]).read_bytes()).hexdigest()
            for label, paths in EPOCHS.items()
        },
        "discovery_fits_sha256": discovery["fits_sha256"],
        "tracklet_response_sha256": hashlib.sha256(response_path.read_bytes()).hexdigest(),
        "chain_metrics_sha256": hashlib.sha256(chain_path.read_bytes()).hexdigest(),
        "detection": {key: detection[key] for key in ("rank", "x", "y", "vx", "vy")},
        "circular_opposition_distance": circular,
        "rho_grid_au": [float(v) for v in rho_grid],
        "planning_parameters": {
            "coverage_sigma": float(args.coverage_sigma),
            "distance_coverage_sigma": float(args.distance_coverage_sigma),
            "distance_samples": int(args.distance_samples),
            "systematic_margin_deg": float(args.systematic_margin_deg),
            "include_two_body": bool(args.include_two_body),
            "cutout_size_px": 85,
            "track_cutout_max_px": args.track_cutout_max_px,
        },
        "epochs": epoch_results,
        "limitations": [
            "Circular-opposition distance is a model-dependent triage prior, not a general measured posterior.",
            "Linearized velocity width is a local scan response diagnostic, not calibrated posterior covariance.",
            "Window coverage of production-chain positions is a post-planning scorecard; completeness still requires physical-object injection through acquisition and scanning.",
            "Contiguous mode encloses the sampled track envelope with a rotation-tolerant square in the tangent approximation, not guaranteed usable detector coverage. Chip gaps, cadence masks and model error still require real-image validation.",
        ],
        "runtime_seconds": time.time() - started,
    }
    out = args.out or experiment / "moving-followup-plan-tno2-validation.json"
    out.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    print(out)
    print(json.dumps({
        "distance_au": circular["distance_au"],
        "distance_sigma_au": circular["linearized_distance_response"]["distance_sigma_au"],
        "window_counts": {label: len(row["windows"]) for label, row in epoch_results.items()},
        "covered": {label: row["production_chain_position_scorecard"]["covered"] for label, row in epoch_results.items()},
        "requested_pixels_per_cadence": {
            label: len(row["windows"]) * row["cutout_size_px"]**2 for label, row in epoch_results.items()
        },
    }, sort_keys=True))


if __name__ == "__main__":
    main()
