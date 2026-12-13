"""Closed-loop scan→response→plan→acquire→mosaic-scan→link artifact graph."""

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import blind_search  # noqa: E402
from moving_followup_execute import PlannedWindowCoverageError, execute_plan, normalize_cutout_shape, scan_code_fingerprint, scan_execution_matches  # noqa: E402
from moving_followup_execution_validation import load_wcs  # noqa: E402
from moving_followup_link import NoCompleteChainError, evaluate_chain_quality, score_multiepoch_candidates, sha256_file, validate_scan_fits_lineage  # noqa: E402
from moving_followup_mosaic import compact_write, validate_mosaic_scan_lineage  # noqa: E402
from moving_followup_mosaic_execute import execute_mosaic_scans  # noqa: E402
from moving_followup_mosaic_validation import load_mosaic_candidates, public_candidate  # noqa: E402
from moving_followup_replan import plan_response_followup, plan_tangent_reference, write_response_plan  # noqa: E402
from moving_followup_response import emit_tracklet_response, production_detection  # noqa: E402
from tess_ephemeris import TessEphemeris  # noqa: E402

EXPERIMENT = Path(__file__).resolve().parent
DISCOVERY_SCAN = EXPERIMENT / "matched-filter-scan-metrics-s19.json"
DISCOVERY_FITS = EXPERIMENT / "sector19" / "tess-s0019-1-4_79.000000_39.000000_85x85_astrocut.fits"
DISCOVERY_GAIA_CACHE = EXPERIMENT / "gaia-dr3-cache.ecsv"
DISCOVERY_RESIDUAL_CACHE = EXPERIMENT / "gaia-residual-cache.npz"
EPHEMERIS_CACHE = EXPERIMENT / "tess-ephemeris-cache"
ORIGINAL_SCANS = {
    "s59": EXPERIMENT / "matched-filter-scan-metrics-s59.json",
    "s73": EXPERIMENT / "matched-filter-scan-metrics-s73.json",
}
CHAIN = EXPERIMENT / "production-chain-validation-metrics.json"
CACHE_EXECUTION_ROOT = EXPERIMENT / "moving-followup-execution"
CACHE_MOSAIC_ROOT = EXPERIMENT / "moving-followup-mosaic-execution"
DEFAULT_OUTPUT_ROOT = EXPERIMENT / "moving-followup-closed-loop"
DEFAULT_SCAN_ARGS = ["--epsf-solver", "fast-normal-equations-v1", "--no-time-controls"]


def load_json(path):
    return json.loads(Path(path).read_text())


def default_target_epochs(original_scan_paths=None):
    original_scan_paths = original_scan_paths or ORIGINAL_SCANS
    rows = {}
    for label, path in original_scan_paths.items():
        metrics = load_json(path)
        rows[label] = {
            "sector": int(label[1:]),
            "reference_epoch_btjd": float(metrics["reference_epoch_btjd"]),
            "pixel_scale_deg": float(metrics["pixel_scale_deg"]),
        }
    return rows


def planned_acquisition_inputs(plan_payload):
    rows = []
    for epoch_label, epoch in sorted(plan_payload["epochs"].items()):
        for window in epoch["windows"]:
            if "cutout_size_px" in epoch:
                size = [int(epoch["cutout_size_px"]), int(epoch["cutout_size_px"])]
            else:
                size = [int(epoch["cutout_height_px"]), int(epoch["cutout_width_px"])]
            rows.append({
                "epoch_label": epoch_label,
                "window_index": int(window["window_index"]),
                "sector": int(epoch["sector"]),
                "ra_deg": float(window["center_ra_deg"]),
                "dec_deg": float(window["center_dec_deg"]),
                "size_px": size,
            })
    return rows


def acquisition_row_matches(row, expected):
    inputs = row.get("inputs") or {}
    try:
        return bool(
            row.get("epoch_label") == expected["epoch_label"]
            and int(row.get("window_index")) == expected["window_index"]
            and int(inputs.get("sector")) == expected["sector"]
            and math.isclose(float(inputs.get("ra_deg")), expected["ra_deg"], rel_tol=0.0, abs_tol=1e-10)
            and math.isclose(float(inputs.get("dec_deg")), expected["dec_deg"], rel_tol=0.0, abs_tol=1e-10)
            and normalize_cutout_shape(inputs.get("size_px")) == expected["size_px"]
        )
    except (TypeError, ValueError):
        return False


def acquisition_file_current(row):
    """Return whether the immutable FITS payload referenced by a manifest still exists."""
    try:
        fits_path = Path(row["fits_path"])
        return fits_path.is_file() and fits_path.stat().st_size == int(row["fits_bytes"])
    except (KeyError, TypeError, ValueError, OSError):
        return False


def execution_manifest_matches_plan(manifest_path, plan_payload):
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        return False
    try:
        manifest = load_json(manifest_path)
    except json.JSONDecodeError:
        return False
    expected = planned_acquisition_inputs(plan_payload)
    actual = sorted(
        manifest.get("acquisitions", []),
        key=lambda row: (row.get("epoch_label", ""), int(row.get("window_index", -1))),
    )
    expected = sorted(expected, key=lambda row: (row["epoch_label"], row["window_index"]))
    return len(actual) == len(expected) and all(
        acquisition_row_matches(row, want) and acquisition_file_current(row)
        for row, want in zip(actual, expected)
    )




def content_addressed_copy(path, prefix):
    """Preserve an immutable copy of a canonical mutable artifact."""
    path = Path(path)
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    target = path.with_name(f"{prefix}-{digest[:16]}.json")
    if target.exists():
        if sha256_file(target) != digest:
            raise RuntimeError(f"content-addressed artifact collision or corruption: {target}")
        return target
    fd, temporary_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
        os.replace(temporary_name, target)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
    return target


def plan_acquisition_cost(plan_payload):
    """Cost proxy for planned TESScut acquisition before TESScut acquisition starts."""
    rows = planned_acquisition_inputs(plan_payload)
    by_epoch = {}
    for row in rows:
        height, width = row["size_px"]
        pixels = int(height) * int(width)
        epoch = by_epoch.setdefault(row["epoch_label"], {"window_count": 0, "requested_pixels_per_cadence": 0})
        epoch["window_count"] += 1
        epoch["requested_pixels_per_cadence"] += pixels
    return {
        "window_count": len(rows),
        "requested_pixels_per_cadence": int(sum(row["size_px"][0] * row["size_px"][1] for row in rows)),
        "by_epoch": by_epoch,
    }


def acquisition_cost_exceeds(cost, max_windows=None, max_pixels_per_cadence=None):
    reasons = []
    if max_windows is not None and cost["window_count"] > int(max_windows):
        reasons.append(f"window_count {cost['window_count']} exceeds limit {int(max_windows)}")
    if max_pixels_per_cadence is not None and cost["requested_pixels_per_cadence"] > int(max_pixels_per_cadence):
        reasons.append(
            f"requested_pixels_per_cadence {cost['requested_pixels_per_cadence']} exceeds limit {int(max_pixels_per_cadence)}"
        )
    return reasons


def acquisition_cache_candidates(cache_root):
    cache_root = Path(cache_root)
    candidates = [cache_root / "moving-followup-execution-manifest.json"]
    candidates.extend(sorted(cache_root.glob("moving-followup-execution-*-manifest.json")))
    candidates.extend(sorted(cache_root.glob("*/moving-followup-execution-*-manifest.json")))
    return candidates


def execute_or_reuse_acquisitions(plan_payload, plan_path, output_root, cache_root=CACHE_EXECUTION_ROOT,
                                  acquire_workers=2, scan_workers=1, scan_args=None, extra_cache_roots=None):
    output_root = Path(output_root)
    cache_candidates = []
    for root in [cache_root, output_root, *(extra_cache_roots or [])]:
        cache_candidates.extend(acquisition_cache_candidates(root))
    for candidate in cache_candidates:
        if execution_manifest_matches_plan(candidate, plan_payload):
            return load_json(candidate), candidate, True
    sectors = {label: int(epoch["sector"]) for label, epoch in plan_payload["epochs"].items()}
    plan_variant = sha256_file(plan_path)[:12]
    fresh_root = Path(output_root) / f"window-acquisitions-{plan_variant}"
    manifest_path = Path(output_root) / f"moving-followup-execution-{plan_variant}-manifest.json"
    manifest = execute_plan(
        plan_path, fresh_root, sectors, acquire_workers=acquire_workers,
        scan_workers=scan_workers, scan_args=scan_args,
        scan_windows=False, manifest_path=manifest_path, precheck_coverage=True,
    )
    return manifest, manifest_path, False




def mosaic_cache_scans_current(cached_manifest, scan_args):
    rows = cached_manifest.get("scans") or []
    if not rows:
        return False
    script_path = EXPERIMENT / "matched_filter_scan.py"
    for row in rows:
        metrics_path = Path(row.get("scan_metrics_path", ""))
        try:
            if not scan_execution_matches(
                metrics_path.parent / "scan-execution.json", script_path,
                row.get("fits_sha256"), scan_args, metrics_path,
            ):
                return False
        except (OSError, json.JSONDecodeError, TypeError):
            return False
    return True


def mosaic_execution_manifest_matches(manifest_path, source_manifest_path, scan_args=None):
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        return False
    try:
        cached = load_json(manifest_path)
    except json.JSONDecodeError:
        return False
    return (
        cached.get("source_execution_manifest_sha256") == sha256_file(source_manifest_path)
        and cached.get("scan_args") == list(scan_args or [])
        and mosaic_cache_scans_current(cached, scan_args)
    )


def mosaic_cache_candidates(cache_root):
    cache_root = Path(cache_root)
    candidates = [cache_root / "moving-followup-mosaic-execution-manifest.json"]
    candidates.extend(sorted(cache_root.glob("mosaic-execution-*/moving-followup-mosaic-execution-manifest.json")))
    candidates.extend(sorted(cache_root.glob("*/mosaic-execution-*/moving-followup-mosaic-execution-manifest.json")))
    return candidates


def execute_or_reuse_mosaic(source_manifest_path, output_root, cache_root=CACHE_MOSAIC_ROOT, scan_args=None,
                            scan_workers=1, extra_cache_roots=None):
    output_root = Path(output_root)
    cache_candidates = []
    for root in [cache_root, output_root, *(extra_cache_roots or [])]:
        cache_candidates.extend(mosaic_cache_candidates(root))
    for candidate in cache_candidates:
        if mosaic_execution_manifest_matches(candidate, source_manifest_path, scan_args):
            return execute_mosaic_scans(
                source_manifest_path, candidate.parent, experiment_dir=EXPERIMENT,
                scan_workers=scan_workers, scan_args=scan_args,
            ), candidate, True
    scan_variant_payload = {
        "scan_args": list(scan_args or []),
        "scan_code_fingerprint": scan_code_fingerprint(EXPERIMENT / "matched_filter_scan.py"),
    }
    scan_variant = hashlib.sha256(json.dumps(scan_variant_payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]
    source_variant = sha256_file(source_manifest_path)[:12]
    fresh_root = Path(output_root) / f"mosaic-execution-{source_variant}-{scan_variant}"
    manifest = execute_mosaic_scans(
        source_manifest_path, fresh_root, experiment_dir=EXPERIMENT,
        scan_workers=scan_workers, scan_args=scan_args,
    )
    return manifest, fresh_root / "moving-followup-mosaic-execution-manifest.json", False




def write_stable_validation(payload, path):
    """Avoid changing artifact identity for runtime-only cache reruns."""
    path = Path(path)
    if path.exists():
        try:
            existing = load_json(path)
        except json.JSONDecodeError:
            existing = None
        if existing is not None:
            current = {key: value for key, value in existing.items() if key != "runtime_seconds"}
            new = {key: value for key, value in payload.items() if key != "runtime_seconds"}
            if current == new:
                return existing
    compact_write(payload, path)
    return payload


def link_closed_loop(plan_path, source_manifest_path, mosaic_manifest_path,
                     discovery_scan_path=DISCOVERY_SCAN, discovery_fits_path=DISCOVERY_FITS,
                     ephemeris_cache_dir=EPHEMERIS_CACHE, chain_metrics_path=None, candidate_rank=1,
                     original_scan_paths=None, candidate_population="consistency_filtered"):
    plan = load_json(plan_path)
    tangent_reference = plan_tangent_reference(plan)
    discovery_scan = load_json(discovery_scan_path)
    discovery_fits_hash = validate_scan_fits_lineage(discovery_scan, discovery_fits_path)
    discovery_wcs = load_wcs(discovery_fits_path)
    discovery = production_detection(
        discovery_scan, candidate_rank=candidate_rank, candidate_population=candidate_population,
    )
    loaded = load_mosaic_candidates(mosaic_manifest_path, source_manifest_path, tangent_reference)
    candidates_by_epoch = loaded[1]
    target_scans = loaded[2]
    target_wcs = loaded[3]
    scan_hashes = loaded[4]
    mosaic_shapes = loaded[6]
    wcs_consistency = loaded[7]
    refs = [float(discovery_scan["reference_epoch_btjd"])]
    refs.extend(float(scan["reference_epoch_btjd"]) for scan in target_scans.values())
    ephemeris = TessEphemeris.load_windows(
        [(min(refs) + 2457000.0 - 15.0, max(refs) + 2457000.0 + 15.0)],
        cache_dir=ephemeris_cache_dir,
        step_hours=3.0,
        cache_only=False,
    )
    candidate_counts = {label: len(rows) for label, rows in candidates_by_epoch.items()}
    try:
        chain = score_multiepoch_candidates(
            discovery, discovery_scan, discovery_wcs,
            candidates_by_epoch, target_scans, target_wcs,
            ephemeris, tangent_reference, plan["rho_grid_au"],
        )
    except NoCompleteChainError as exc:
        return {
            "tangent_reference": tangent_reference,
            "discovery_fits_sha256": discovery_fits_hash,
            "discovery_candidate": discovery,
            "scan_metrics_sha256_by_epoch": scan_hashes,
            "mosaic_shapes": mosaic_shapes,
            "wcs_consistency": wcs_consistency,
            "candidate_counts": candidate_counts,
            "chain_outcome": {
                "status": "no_complete_chain",
                "reason": str(exc),
                "missing_epochs": list(exc.missing_epochs),
            },
            "chain_quality": None,
            "selected_chain": None,
            "post_selection_chain_scorecard": None,
        }
    scorecard = None
    if chain_metrics_path is not None:
        original_scan_paths = original_scan_paths or ORIGINAL_SCANS
        chain_metrics = load_json(chain_metrics_path)
        scorecard = {}
        from moving_followup_link import angular_separation_deg  # noqa: PLC0415
        for label, match in chain["epoch_matches"].items():
            actual = chain_metrics["top_physical_chain"]["epoch_positions"][label]
            separation = angular_separation_deg(
                {"ra_deg": match["candidate"]["ra_deg"], "dec_deg": match["candidate"]["dec_deg"]},
                {"ra_deg": actual["ra_deg"], "dec_deg": actual["dec_deg"]},
            )
            original_scan = load_json(original_scan_paths[label])
            chain_rank = int(chain_metrics["top_physical_chain"]["epoch_ranks"][label])
            chain_detection = next(
                row for row in original_scan["post_selection_candidate_matched_calibrations"]
                if int(row["rank"]) == chain_rank
            )
            velocity_error = float(max(
                abs(match["candidate"]["vx"] - chain_detection["vx"]),
                abs(match["candidate"]["vy"] - chain_detection["vy"]),
            ))
            pixel_scale = float(match["candidate"]["scan_metrics_object"]["pixel_scale_deg"])
            scorecard[label] = {
                "position_error_deg": float(separation),
                "position_error_px": float(separation / pixel_scale),
                "velocity_error_px_day": velocity_error,
                "position_within_two_pixels": bool(separation / pixel_scale <= 2.0),
                "velocity_within_one_grid_step": bool(velocity_error <= 0.04 + 1e-12),
            }
    return {
        "tangent_reference": tangent_reference,
        "discovery_fits_sha256": discovery_fits_hash,
        "discovery_candidate": discovery,
        "scan_metrics_sha256_by_epoch": scan_hashes,
        "mosaic_shapes": mosaic_shapes,
        "wcs_consistency": wcs_consistency,
        "candidate_counts": candidate_counts,
        "chain_outcome": {"status": "linked", "reason": None, "missing_epochs": []},
        "chain_quality": evaluate_chain_quality(chain, plan["rho_grid_au"]),
        "selected_chain": {
            "distance_au": chain["distance_au"],
            "score": chain["score"],
            "second_best_rho_score": chain.get("second_best_rho_score"),
            "nearest_alternative_chain": chain.get("nearest_alternative_chain"),
            "nearest_alternative_chain_score": chain.get("nearest_alternative_chain_score"),
            "nearest_alternative_chain_score_ratio": chain.get("nearest_alternative_chain_score_ratio"),
            "rho_score_curve": chain.get("rho_score_curve"),
            "tolerances": chain["tolerances"],
            "epoch_matches": {
                label: {
                    "candidate": public_candidate(match["candidate"]),
                    "score": match["score"],
                    "position_residual_deg": match["residual"]["position_norm_deg"],
                    "rate_residual_deg_day": match["residual"]["rate_norm_deg_day"],
                }
                for label, match in chain["epoch_matches"].items()
            },
        },
        "post_selection_chain_scorecard": scorecard,
    }


def run_closed_loop(output_root=DEFAULT_OUTPUT_ROOT, discovery_scan_path=DISCOVERY_SCAN,
                    discovery_fits_path=DISCOVERY_FITS, gaia_cache_path=DISCOVERY_GAIA_CACHE,
                    residual_cache_path=DISCOVERY_RESIDUAL_CACHE, ephemeris_cache_dir=EPHEMERIS_CACHE,
                    target_epochs=None, cache_execution_root=CACHE_EXECUTION_ROOT,
                    cache_mosaic_root=CACHE_MOSAIC_ROOT, extra_cache_roots=None, chain_metrics_path=None,
                    original_scan_paths=None, candidate_rank=1, scan_args=None, acquire_workers=2,
                    scan_workers=1, force_response=False, max_windows=None, max_pixels_per_cadence=None,
                    candidate_population="consistency_filtered"):
    started = time.time()
    for name, value in (("max_windows", max_windows), ("max_pixels_per_cadence", max_pixels_per_cadence)):
        if value is not None and int(value) < 1:
            raise ValueError(f"{name} must be positive")
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    scan_args = list(scan_args or DEFAULT_SCAN_ARGS)
    canonical_response_path = output_root / "tracklet-response.json"
    response, response_recomputed = emit_tracklet_response(
        discovery_scan_path, discovery_fits_path, gaia_cache_path, residual_cache_path, ephemeris_cache_dir,
        canonical_response_path, candidate_rank=candidate_rank, force=force_response,
        candidate_population=candidate_population,
    )
    response_path = content_addressed_copy(canonical_response_path, "tracklet-response")
    discovery_scan = load_json(discovery_scan_path)
    detection = production_detection(
        discovery_scan, candidate_rank=candidate_rank, candidate_population=candidate_population,
    )
    discovery_wcs = load_wcs(discovery_fits_path)
    target_epochs = target_epochs or default_target_epochs(original_scan_paths)
    refs = [float(discovery_scan["reference_epoch_btjd"])]
    refs.extend(float(row["reference_epoch_btjd"]) for row in target_epochs.values())
    ephemeris = TessEphemeris.load_windows(
        [(min(refs) + 2457000.0 - 15.0, max(refs) + 2457000.0 + 15.0)],
        cache_dir=ephemeris_cache_dir,
        step_hours=3.0,
        cache_only=False,
    )
    tangent_reference = {"ra_deg": float(discovery_scan["center_ra"]), "dec_deg": float(discovery_scan["center_dec"])}
    planning_parameters = {
        "coverage_sigma": 2.0,
        "distance_coverage_sigma": 3.0,
        "distance_samples": 5,
        "systematic_margin_deg": 0.0,
        "include_two_body": True,
        "window_layout": "tile",
        "cutout_size_px": 85,
        "scan_margin_px": 8,
        "edge_padding_px": 1,
        "rotation_guard_deg": 10.0,
    }
    circular, rho_grid, epoch_results = plan_response_followup(
        detection, discovery_scan, discovery_wcs, response, ephemeris, tangent_reference, target_epochs,
        coverage_sigma=planning_parameters["coverage_sigma"],
        distance_coverage_sigma=planning_parameters["distance_coverage_sigma"],
        distance_samples=planning_parameters["distance_samples"],
        systematic_margin_deg=planning_parameters["systematic_margin_deg"],
        include_two_body=planning_parameters["include_two_body"],
        window_layout=planning_parameters["window_layout"],
        cutout_size_px=planning_parameters["cutout_size_px"],
        scan_margin_px=planning_parameters["scan_margin_px"],
        edge_padding_px=planning_parameters["edge_padding_px"],
        rotation_guard_deg=planning_parameters["rotation_guard_deg"],
    )
    canonical_plan_path = output_root / "moving-followup-response-plan.json"
    plan_payload = write_response_plan(
        discovery_scan_path, response_path, detection, discovery_scan, circular, rho_grid,
        epoch_results, planning_parameters, canonical_plan_path,
    )
    plan_path = content_addressed_copy(canonical_plan_path, "moving-followup-response-plan")
    acquisition_cost = plan_acquisition_cost(plan_payload)
    cost_reasons = acquisition_cost_exceeds(
        acquisition_cost, max_windows=max_windows, max_pixels_per_cadence=max_pixels_per_cadence,
    )
    if cost_reasons:
        payload = blind_search.json_ready({
            "schema": "astro-moving-followup-closed-loop-validation-v1",
            "generated_by": "experiments/tess-tno2-sector19/moving_followup_closed_loop.py",
            "inputs": {
                "discovery_scan_sha256": sha256_file(discovery_scan_path),
                "discovery_fits_sha256": sha256_file(discovery_fits_path),
                "tracklet_response_sha256": sha256_file(response_path),
                "tracklet_response_file": response_path.name,
                "response_plan_sha256": sha256_file(plan_path),
                "response_plan_file": plan_path.name,
                "candidate_rank": int(candidate_rank),
                "candidate_population": candidate_population,
            },
            "execution": {
                "scan_args": scan_args,
                "response_recomputed": bool(response_recomputed),
                "acquisition_cache_hit": False,
                "mosaic_cache_hit": False,
                "truth_free_tangent_reference": tangent_reference,
                "window_counts": {label: len(epoch["windows"]) for label, epoch in plan_payload["epochs"].items()},
                "acquisition_cost": acquisition_cost,
                "cost_limits": {
                    "max_windows": None if max_windows is None else int(max_windows),
                    "max_pixels_per_cadence": None if max_pixels_per_cadence is None else int(max_pixels_per_cadence),
                },
            },
            "circular_opposition_distance": plan_payload["circular_opposition_distance"],
            "rho_grid_au": plan_payload["rho_grid_au"],
            "discovery_candidate": detection,
            "chain_outcome": {
                "status": "cost_skipped",
                "reason": "; ".join(cost_reasons),
                "missing_epochs": [],
            },
            "chain_quality": None,
            "selected_chain": None,
            "post_selection_chain_scorecard": None,
            "limitations": [
                "the candidate was rejected by explicit acquisition-cost policy before TESScut acquisition, mosaic scanning, or linking",
                "cost is a requested-pixel/window triage proxy, not a calibrated runtime or false-alarm budget",
            ],
            "runtime_seconds": time.time() - started,
        })
        write_stable_validation(payload, output_root / "moving-followup-closed-loop-validation.json")
        return payload
    try:
        source_manifest, source_manifest_path, acquisition_cache_hit = execute_or_reuse_acquisitions(
            plan_payload, plan_path, output_root, cache_root=cache_execution_root,
            acquire_workers=acquire_workers, scan_workers=scan_workers, scan_args=scan_args,
            extra_cache_roots=extra_cache_roots,
        )
    except PlannedWindowCoverageError as exc:
        payload = blind_search.json_ready({
            "schema": "astro-moving-followup-closed-loop-validation-v1",
            "generated_by": "experiments/tess-tno2-sector19/moving_followup_closed_loop.py",
            "inputs": {
                "discovery_scan_sha256": sha256_file(discovery_scan_path),
                "discovery_fits_sha256": sha256_file(discovery_fits_path),
                "tracklet_response_sha256": sha256_file(response_path),
                "tracklet_response_file": response_path.name,
                "response_plan_sha256": sha256_file(plan_path),
                "response_plan_file": plan_path.name,
                "candidate_rank": int(candidate_rank),
                "candidate_population": candidate_population,
            },
            "execution": {
                "scan_args": scan_args,
                "response_recomputed": bool(response_recomputed),
                "acquisition_cache_hit": False,
                "mosaic_cache_hit": False,
                "truth_free_tangent_reference": tangent_reference,
                "window_counts": {label: len(epoch["windows"]) for label, epoch in plan_payload["epochs"].items()},
                "acquisition_cost": acquisition_cost,
                "cost_limits": {
                    "max_windows": None if max_windows is None else int(max_windows),
                    "max_pixels_per_cadence": None if max_pixels_per_cadence is None else int(max_pixels_per_cadence),
                },
                "coverage_missing_windows": exc.missing_windows,
            },
            "circular_opposition_distance": plan_payload["circular_opposition_distance"],
            "rho_grid_au": plan_payload["rho_grid_au"],
            "discovery_candidate": detection,
            "chain_outcome": {
                "status": "target_coverage_incomplete",
                "reason": str(exc),
                "missing_epochs": [],
            },
            "chain_quality": None,
            "selected_chain": None,
            "post_selection_chain_scorecard": None,
            "limitations": [
                "at least one planned window center lies outside the requested target-sector coverage, so the complete planned scan unit was not acquired",
                "target_coverage_incomplete is an execution/geometry outcome, not a physical non-detection; partial-window positive-evidence scanning is not yet implemented",
                "coverage preflight checks window centers; it is not a full footprint or cutout-quality model",
            ],
            "runtime_seconds": time.time() - started,
        })
        write_stable_validation(payload, output_root / "moving-followup-closed-loop-validation.json")
        return payload
    mosaic_manifest, mosaic_manifest_path, mosaic_cache_hit = execute_or_reuse_mosaic(
        source_manifest_path, output_root, cache_root=cache_mosaic_root,
        scan_args=scan_args, scan_workers=scan_workers, extra_cache_roots=extra_cache_roots,
    )
    for scan_row in mosaic_manifest["scans"]:
        label = scan_row["epoch_label"]
        validate_mosaic_scan_lineage(
            scan_row, mosaic_manifest["epochs"][label], scan_row["scan_metrics_path"],
            source_manifest_path=source_manifest_path, mosaic_manifest=mosaic_manifest,
        )
    link = link_closed_loop(
        plan_path, source_manifest_path, mosaic_manifest_path,
        discovery_scan_path=discovery_scan_path,
        discovery_fits_path=discovery_fits_path,
        ephemeris_cache_dir=ephemeris_cache_dir,
        chain_metrics_path=chain_metrics_path,
        candidate_rank=candidate_rank,
        original_scan_paths=original_scan_paths,
        candidate_population=candidate_population,
    )
    payload = blind_search.json_ready({
        "schema": "astro-moving-followup-closed-loop-validation-v1",
        "generated_by": "experiments/tess-tno2-sector19/moving_followup_closed_loop.py",
        "inputs": {
            "discovery_scan_sha256": sha256_file(discovery_scan_path),
            "discovery_fits_sha256": link["discovery_fits_sha256"],
            "tracklet_response_sha256": sha256_file(response_path),
            "tracklet_response_file": response_path.name,
            "response_plan_sha256": sha256_file(plan_path),
            "response_plan_file": plan_path.name,
            "source_execution_manifest_sha256": sha256_file(source_manifest_path),
            "mosaic_execution_manifest_sha256": sha256_file(mosaic_manifest_path),
            "candidate_rank": int(candidate_rank),
            "candidate_population": candidate_population,
        },
        "execution": {
            "scan_args": scan_args,
            "response_recomputed": bool(response_recomputed),
            "acquisition_cache_hit": bool(acquisition_cache_hit),
            "mosaic_cache_hit": bool(mosaic_cache_hit),
            "truth_free_tangent_reference": link["tangent_reference"],
            "window_counts": {label: len(epoch["windows"]) for label, epoch in plan_payload["epochs"].items()},
            "acquisition_cost": acquisition_cost,
            "cost_limits": {
                "max_windows": None if max_windows is None else int(max_windows),
                "max_pixels_per_cadence": None if max_pixels_per_cadence is None else int(max_pixels_per_cadence),
            },
            "mosaic_shapes": link["mosaic_shapes"],
            "wcs_consistency": link["wcs_consistency"],
            "candidate_counts": link["candidate_counts"],
            "scan_metrics_sha256_by_epoch": link["scan_metrics_sha256_by_epoch"],
            "epsf_solver_counts": dict(Counter(row.get("epsf_solver") for row in mosaic_manifest["scans"])),
        },
        "circular_opposition_distance": plan_payload["circular_opposition_distance"],
        "rho_grid_au": plan_payload["rho_grid_au"],
        "discovery_candidate": link["discovery_candidate"],
        "chain_outcome": link["chain_outcome"],
        "chain_quality": link["chain_quality"],
        "selected_chain": link["selected_chain"],
        "post_selection_chain_scorecard": link["post_selection_chain_scorecard"],
        "limitations": [
            "the loop is truth-free through candidate selection and linking; regression-chain agreement is a post-selection scorecard only",
            "linearized velocity response and circular-opposition distance are triage diagnostics, not calibrated posterior covariance",
            "cache reuse is accepted only when acquisition inputs match the response-derived plan semantically; byte-identical plan provenance is not required for immutable cached cutouts",
            "this regression validates the artifact graph on the TNO-2 detection; batch operation still needs cross-candidate acquisition reuse, adaptive budgeting, and false-alarm calibration",
        ],
        "runtime_seconds": time.time() - started,
    })
    out_path = output_root / "moving-followup-closed-loop-validation.json"
    write_stable_validation(payload, out_path)
    return payload


def parse_target_epoch_spec(value):
    """Parse label=sector:reference_btjd[:pixel_scale_deg]."""
    label, payload = value.split("=", 1)
    parts = payload.split(":")
    if len(parts) not in (2, 3):
        raise ValueError("target epoch must be label=sector:reference_btjd[:pixel_scale_deg]")
    return label, {
        "sector": int(parts[0]),
        "reference_epoch_btjd": float(parts[1]),
        **({"pixel_scale_deg": float(parts[2])} if len(parts) == 3 else {}),
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--discovery-scan", type=Path, default=DISCOVERY_SCAN)
    parser.add_argument("--discovery-fits", type=Path, default=DISCOVERY_FITS)
    parser.add_argument("--gaia-cache", type=Path, default=DISCOVERY_GAIA_CACHE)
    parser.add_argument("--residual-cache", type=Path, default=DISCOVERY_RESIDUAL_CACHE)
    parser.add_argument("--ephemeris-cache", type=Path, default=EPHEMERIS_CACHE)
    parser.add_argument("--target-epoch", action="append", default=[], help="label=sector:reference_btjd[:pixel_scale_deg]; repeatable")
    parser.add_argument("--candidate-rank", type=int, default=1)
    parser.add_argument("--acquire-workers", type=int, default=2)
    parser.add_argument("--scan-workers", type=int, default=1)
    parser.add_argument("--force-response", action="store_true")
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--max-pixels-per-cadence", type=int, default=None)
    parser.add_argument("--no-regression-scorecard", action="store_true")
    args = parser.parse_args(argv)
    target_epochs = dict(parse_target_epoch_spec(value) for value in args.target_epoch) or None
    regression_inputs = (
        not args.no_regression_scorecard
        and args.discovery_scan == DISCOVERY_SCAN
        and args.discovery_fits == DISCOVERY_FITS
        and target_epochs is None
    )
    payload = run_closed_loop(
        output_root=args.output_root,
        discovery_scan_path=args.discovery_scan,
        discovery_fits_path=args.discovery_fits,
        gaia_cache_path=args.gaia_cache,
        residual_cache_path=args.residual_cache,
        ephemeris_cache_dir=args.ephemeris_cache,
        target_epochs=target_epochs,
        chain_metrics_path=CHAIN if regression_inputs else None,
        candidate_rank=args.candidate_rank,
        acquire_workers=args.acquire_workers,
        scan_workers=args.scan_workers,
        force_response=args.force_response,
        max_windows=args.max_windows,
        max_pixels_per_cadence=args.max_pixels_per_cadence,
    )
    selected = payload["selected_chain"]
    print(json.dumps({
        "chain_status": payload["chain_outcome"]["status"],
        "score": None if selected is None else selected["score"],
        "distance_au": None if selected is None else selected["distance_au"],
        "positions_px": {
            label: row["position_error_px"]
            for label, row in (payload["post_selection_chain_scorecard"] or {}).items()
        },
        "cache": {
            "response_recomputed": payload["execution"]["response_recomputed"],
            "acquisition_cache_hit": payload["execution"]["acquisition_cache_hit"],
            "mosaic_cache_hit": payload["execution"]["mosaic_cache_hit"],
        },
    }, sort_keys=True))


if __name__ == "__main__":
    main()
