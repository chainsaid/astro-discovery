"""Response-driven moving-followup window planning without benchmark truth."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import blind_search  # noqa: E402
import circular_opposition as co  # noqa: E402
import moving_followup as mf  # noqa: E402
import moving_followup_plan as plan  # noqa: E402
from gaia_starfield import sha256_file  # noqa: E402


def compact_write(payload, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def circular_distance_and_grid(detection, scan_metrics, velocity_covariance, distance_coverage_sigma=3.0, distance_samples=5):
    path_info = scan_metrics.get("exact_observer_path") or {}
    if "linear_slope_px_day" not in path_info or "reference_rho_au" not in path_info:
        raise ValueError("scan metrics lack exact observer-path lineage required for response-driven planning")
    slope = path_info["linear_slope_px_day"]
    reference_rho = float(path_info["reference_rho_au"])
    circular = co.solve_circular_opposition(detection["vx"], detection["vy"], slope, reference_rho)
    circular["linearized_distance_response"] = co.circular_opposition_distance_covariance(
        circular["distance_au"], slope, reference_rho, velocity_covariance,
    )
    rho_grid = co.distance_grid(
        circular["distance_au"],
        circular["linearized_distance_response"]["distance_sigma_au"],
        coverage_sigma=distance_coverage_sigma,
        sample_count=distance_samples,
    )
    return circular, rho_grid


def prediction_points_for_epoch(detection, scan_metrics, discovery_wcs, ephemeris, tangent_reference,
                                target_epoch, rho_grid, include_two_body=True):
    points = []
    for rho in rho_grid:
        state = mf.scan_truth_from_detection(
            detection, scan_metrics, discovery_wcs, ephemeris, tangent_reference, distance_au=float(rho),
        )
        linear = mf.propagate_truth_at_epoch(state, discovery_wcs, target_epoch, ephemeris, tangent_reference)
        points.append({
            "model": "scan-corrected-linear",
            "rho_au": float(rho),
            "ra_deg": linear["ra_deg"],
            "dec_deg": linear["dec_deg"],
        })
        if include_two_body:
            position0, velocity0, _ = mf.circular_orbit_state_from_truth(
                state, discovery_wcs, detection["x"], detection["y"], ephemeris,
            )
            orbit = mf.propagate_orbit_at_epoch(
                position0, velocity0, state["reference_epoch_btjd"], target_epoch, ephemeris, discovery_wcs,
            )
            points.append({
                "model": "zero-radial-two-body-triage",
                "rho_au": float(rho),
                "ra_deg": orbit["ra_deg"],
                "dec_deg": orbit["dec_deg"],
            })
    return points


def center_prediction(detection, scan_metrics, discovery_wcs, ephemeris, tangent_reference, target_epoch, rho_grid):
    center_rho = float(rho_grid[len(rho_grid) // 2])
    state = mf.scan_truth_from_detection(
        detection, scan_metrics, discovery_wcs, ephemeris, tangent_reference, distance_au=center_rho,
    )
    return mf.propagate_truth_at_epoch(state, discovery_wcs, target_epoch, ephemeris, tangent_reference)


def plan_response_followup(detection, scan_metrics, discovery_wcs, response, ephemeris, tangent_reference,
                           target_epochs, coverage_sigma=2.0, distance_coverage_sigma=3.0,
                           distance_samples=5, systematic_margin_deg=0.0, include_two_body=True,
                           window_layout="tile", cutout_size_px=85, scan_margin_px=8,
                           edge_padding_px=1, rotation_guard_deg=10.0):
    physical_epochs = {}
    if scan_metrics.get("sector") is not None:
        physical_epochs[int(scan_metrics["sector"])] = "discovery"
    for label, target in sorted(target_epochs.items()):
        key = int(target["sector"])
        if key in physical_epochs:
            raise ValueError(
                f"target epochs {physical_epochs[key]!r} and {label!r} duplicate sector {key} and would double-count overlapping observations"
            )
        physical_epochs[key] = label
    covariance = np.asarray(response["velocity_response"]["linearized_covariance_px_day2"], dtype=float)
    circular, rho_grid = circular_distance_and_grid(
        detection, scan_metrics, covariance,
        distance_coverage_sigma=distance_coverage_sigma,
        distance_samples=distance_samples,
    )
    epoch_results = {}
    for label, target in sorted(target_epochs.items()):
        target_epoch = float(target["reference_epoch_btjd"])
        target_pixel_scale = float(target.get("pixel_scale_deg") or scan_metrics["pixel_scale_deg"])
        points = prediction_points_for_epoch(
            detection, scan_metrics, discovery_wcs, ephemeris, tangent_reference,
            target_epoch, rho_grid, include_two_body=include_two_body,
        )
        center = center_prediction(
            detection, scan_metrics, discovery_wcs, ephemeris, tangent_reference, target_epoch, rho_grid,
        )
        dt = target_epoch - float(scan_metrics["reference_epoch_btjd"])
        velocity_radius = plan.velocity_envelope_radius_deg(
            covariance, float(scan_metrics["pixel_scale_deg"]), dt, coverage_sigma=coverage_sigma,
        )
        radius = velocity_radius + float(systematic_margin_deg)
        if window_layout == "rectangle":
            planned = plan.plan_tangent_rectangle(
                points, radius, target_pixel_scale, center["ra_deg"], center["dec_deg"],
                scan_margin_px=scan_margin_px, edge_padding_px=edge_padding_px,
                rotation_guard_deg=rotation_guard_deg,
            )
            window = planned["windows"][0]
            shape = {
                "cutout_width_px": int(window["width_px"]),
                "cutout_height_px": int(window["height_px"]),
                "window_width_deg": float(window["width_deg"]),
                "window_height_deg": float(window["height_deg"]),
                "cutout_area_px": int(window["width_px"]) * int(window["height_px"]),
                "tesscut_area_limit_px": 10000,
                "direct_tesscut_area_limit_exceeded": bool(int(window["width_px"]) * int(window["height_px"]) > 10000),
            }
        elif window_layout == "tile":
            window_width = float(cutout_size_px) * target_pixel_scale
            planned = plan.plan_tangent_windows(
                points, radius, window_width, center["ra_deg"], center["dec_deg"],
            )
            shape = {"cutout_size_px": int(cutout_size_px), "window_width_deg": float(window_width)}
        else:
            raise ValueError(f"unsupported window layout {window_layout!r}")
        epoch_results[label] = {
            **planned,
            **shape,
            "sector": int(target["sector"]),
            "target_epoch_btjd": target_epoch,
            "elapsed_days": float(dt),
            "velocity_envelope_radius_deg": velocity_radius,
            "systematic_margin_deg": float(systematic_margin_deg),
            "prediction_points": points,
        }
    return circular, rho_grid, epoch_results


def write_response_plan(scan_metrics_path, response_path, detection, scan_metrics, circular, rho_grid,
                        epoch_results, planning_parameters, out_path):
    payload = blind_search.json_ready({
        "schema": "astro-moving-followup-response-plan-v1",
        "generated_by": "experiments/tess-tno2-sector19/moving_followup_replan.py",
        "inputs": {
            "scan_metrics_sha256": sha256_file(scan_metrics_path),
            "tracklet_response_sha256": sha256_file(response_path),
            "detection_rank": int(detection["rank"]),
        },
        "detection": detection,
        "observer_path_lineage": scan_metrics.get("exact_observer_path"),
        "circular_opposition_distance": circular,
        "rho_grid_au": [float(v) for v in rho_grid],
        "planning_parameters": planning_parameters,
        "epochs": epoch_results,
        "limitations": [
            "circular-opposition distance is a model-dependent triage prior, not a general measured posterior",
            "linearized velocity width is a local scan-response diagnostic, not calibrated posterior covariance",
            "windows are planned from truth-free scan response only; object validation may be added only as a post-selection scorecard",
            "tile layouts are acquisition inputs for raw-grid-aligned mosaic scan units rather than complete independent scan units",
        ],
    })
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    compact_write(payload, out_path)
    return payload


def plan_tangent_reference(plan_payload):
    """Truth-free midpoint of all planned window centers."""
    ras = []
    decs = []
    for epoch in plan_payload["epochs"].values():
        for window in epoch["windows"]:
            ras.append(float(window["center_ra_deg"]))
            decs.append(float(window["center_dec_deg"]))
    if not ras:
        raise ValueError("cannot derive a tangent reference from an empty plan")
    # Followup envelopes are currently degree-scale and away from the RA wrap.
    # A wrapped-region implementation must choose an unwrapped circular midpoint.
    if max(ras) - min(ras) > 180.0:
        raise ValueError("planned windows cross the RA wrap; midpoint reference is ambiguous")
    return {
        "ra_deg": float((min(ras) + max(ras)) / 2.0),
        "dec_deg": float((min(decs) + max(decs)) / 2.0),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="library module; use moving_followup_closed_loop.py for execution")
    parser.parse_args(argv)
    raise SystemExit("use moving_followup_closed_loop.py to emit and execute a response-driven plan")


if __name__ == "__main__":
    main()
