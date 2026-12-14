"""Truth-free linking against already acquired/scanned target-sector cutouts."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cross_epoch_injection_recovery import tangent_rate_from_pixel_velocity  # noqa: E402
from gaia_starfield import sha256_file  # noqa: E402
from moving_followup_closed_loop import content_addressed_copy  # noqa: E402
from moving_followup_execution_validation import load_wcs  # noqa: E402
from moving_followup_link import (  # noqa: E402
    NoCompleteChainError,
    evaluate_chain_quality,
    production_candidates,
    score_multiepoch_candidates,
    validate_scan_fits_lineage,
)
from moving_followup_mosaic import compact_write  # noqa: E402
from moving_followup_mosaic_validation import public_candidate  # noqa: E402
from moving_followup_replan import circular_distance_and_grid  # noqa: E402
from moving_followup_response import emit_tracklet_response, production_detection  # noqa: E402
from tess_ephemeris import TessEphemeris  # noqa: E402


def parse_target_scan_spec(value):
    label, pair = value.split("=", 1)
    scan_path, fits_path = pair.split(",", 1)
    return label, {"scan_path": Path(scan_path), "fits_path": Path(fits_path)}


def scan_derived_target_epochs(target_scan_specs):
    rows = {}
    for label, spec in sorted(target_scan_specs.items()):
        scan_metrics = json.loads(Path(spec["scan_path"]).read_text())
        if scan_metrics.get("pixel_scale_deg") is None:
            raise ValueError(f"target scan metrics missing pixel_scale_deg: {spec['scan_path']}")
        rows[label] = {
            "sector": int(scan_metrics["sector"]),
            "reference_epoch_btjd": float(scan_metrics["reference_epoch_btjd"]),
            "pixel_scale_deg": float(scan_metrics["pixel_scale_deg"]),
        }
    return rows


def load_existing_scan_epoch(label, scan_path, fits_path, tangent_reference):
    scan_path = Path(scan_path)
    fits_path = Path(fits_path)
    scan_metrics = json.loads(scan_path.read_text())
    fits_hash = validate_scan_fits_lineage(scan_metrics, fits_path)
    wcs = load_wcs(fits_path)
    rows = []
    for candidate in production_candidates(scan_metrics, require_consistency=False):
        ra, dec = wcs.pixel_to_world_values(float(candidate["x"]), float(candidate["y"]))
        vxi, veta = tangent_rate_from_pixel_velocity(
            wcs, candidate["x"], candidate["y"], candidate["vx"], candidate["vy"], tangent_reference["dec_deg"],
        )
        rows.append({
            **candidate,
            "ra_deg": float(ra),
            "dec_deg": float(dec),
            "tangent_rate_deg_day": [float(vxi), float(veta)],
            "epoch_label": label,
            "window_index": 0,
            "scan_metrics_object": scan_metrics,
            "wcs_object": wcs,
            "scan_metrics_sha256": sha256_file(scan_path),
            "fits_sha256": fits_hash,
            "duplicate_member_count": 1,
        })
    return scan_metrics, wcs, rows, fits_hash


def evaluate_preexisting_scan_link(discovery_scan_path, discovery_fits_path, target_scan_specs,
                                   ephemeris_cache_dir, rho_grid, candidate_rank=1, out_path=None,
                                   tracklet_response_path=None, candidate_population="consistency_filtered"):
    discovery_scan_path = Path(discovery_scan_path)
    discovery_fits_path = Path(discovery_fits_path)
    discovery_scan = json.loads(discovery_scan_path.read_text())
    discovery_fits_hash = validate_scan_fits_lineage(discovery_scan, discovery_fits_path)
    discovery_wcs = load_wcs(discovery_fits_path)
    discovery = production_detection(
        discovery_scan, candidate_rank=candidate_rank,
        candidate_population=resolve_candidate_population(discovery_scan, candidate_population),
    )
    tangent_reference = {"ra_deg": float(discovery_scan["center_ra"]), "dec_deg": float(discovery_scan["center_dec"])}

    discovery_sector = int(discovery_scan["sector"])
    used_sectors = {discovery_sector: "discovery"}
    target_scans = {}
    target_wcs = {}
    candidates_by_epoch = {}
    scan_hashes = {}
    fits_hashes = {}
    candidate_counts = {}
    refs = [float(discovery_scan["reference_epoch_btjd"])]
    for label, spec in sorted(target_scan_specs.items()):
        scan_metrics, wcs, rows, fits_hash = load_existing_scan_epoch(
            label, spec["scan_path"], spec["fits_path"], tangent_reference,
        )
        sector = int(scan_metrics["sector"])
        if sector in used_sectors:
            raise ValueError(
                f"target scan {label!r} duplicates sector {sector} already used by {used_sectors[sector]!r}"
            )
        used_sectors[sector] = label
        target_scans[label] = scan_metrics
        target_wcs[label] = wcs
        candidates_by_epoch[label] = rows
        scan_hashes[label] = sha256_file(spec["scan_path"])
        fits_hashes[label] = fits_hash
        candidate_counts[label] = len(rows)
        refs.append(float(scan_metrics["reference_epoch_btjd"]))

    ephemeris = TessEphemeris.load_windows(
        [(min(refs) + 2457000.0 - 15.0, max(refs) + 2457000.0 + 15.0)],
        cache_dir=ephemeris_cache_dir,
        step_hours=3.0,
        cache_only=False,
    )
    try:
        chain = score_multiepoch_candidates(
            discovery, discovery_scan, discovery_wcs,
            candidates_by_epoch, target_scans, target_wcs,
            ephemeris, tangent_reference, rho_grid,
        )
        chain_outcome = {"status": "linked", "reason": None, "missing_epochs": []}
        selected_chain = {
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
        }
        chain_quality = evaluate_chain_quality(chain, rho_grid)
    except NoCompleteChainError as exc:
        chain = None
        chain_outcome = {
            "status": "no_complete_chain",
            "reason": str(exc),
            "missing_epochs": list(exc.missing_epochs),
        }
        selected_chain = None
        chain_quality = None

    payload = {
        "schema": "astro-moving-followup-scan-reuse-validation-v1",
        "generated_by": "experiments/tess-tno2-sector19/moving_followup_scan_reuse.py",
        "inputs": {
            "discovery_scan_sha256": sha256_file(discovery_scan_path),
            "discovery_fits_sha256": discovery_fits_hash,
            "candidate_rank": int(candidate_rank),
            "tracklet_response_file": None if tracklet_response_path is None else Path(tracklet_response_path).name,
            "tracklet_response_sha256": None if tracklet_response_path is None else sha256_file(tracklet_response_path),
            "target_scan_sha256_by_epoch": scan_hashes,
            "target_fits_sha256_by_epoch": fits_hashes,
        },
        "scan_unit": "preexisting fixed-center production scans",
        "tangent_reference": tangent_reference,
        "rho_grid_au": [float(row) for row in rho_grid],
        "candidate_counts": candidate_counts,
        "discovery_candidate": discovery,
        "chain_outcome": chain_outcome,
        "chain_quality": chain_quality,
        "selected_chain": selected_chain,
        "limitations": [
            "fixed-center target scans are geometrically incomplete for movers, so no_complete_chain here is not evidence of physical absence",
            "consistency-failed partial-track candidates are allowed in hierarchical linking and their status is explicitly reported",
            "scan-state linking uses linear heliocentric-rate extrapolation, not a full orbital posterior; long-baseline curvature can inflate residuals",
            "chain quality gates are heuristic triage informed by TNO-2 controls, not calibrated global false-alarm probabilities",
        ],
    }
    if out_path is not None:
        compact_write(payload, out_path)
    return payload


def resolve_candidate_population(scan_metrics, requested="consistency_filtered"):
    """Fall back to scan-state candidates when the consistency-filtered list is empty.

    Older fixed-format production scans predate the consistency filter, so their
    filtered list is empty even though scan-state candidates exist; control
    calibration over those scans must use the scan-state population explicitly.
    """
    if requested != "consistency_filtered":
        return requested
    rows = scan_metrics.get("post_selection_consistency_filtered_candidates") or []
    if rows:
        return requested
    scan_state = scan_metrics.get("post_selection_candidate_matched_calibrations") or []
    if scan_state:
        return "scan_state"
    return requested


def infer_response_rho_grid(discovery_scan_path, discovery_fits_path, gaia_cache_path, residual_cache_path,
                            ephemeris_cache_dir, response_path, candidate_rank=1,
                            candidate_population="consistency_filtered"):
    scan_metrics_probe = json.loads(Path(discovery_scan_path).read_text())
    candidate_population = resolve_candidate_population(scan_metrics_probe, candidate_population)
    response, _ = emit_tracklet_response(
        discovery_scan_path, discovery_fits_path, gaia_cache_path, residual_cache_path, ephemeris_cache_dir,
        response_path, candidate_rank=candidate_rank, force=False,
        candidate_population=candidate_population,
    )
    scan_metrics = json.loads(Path(discovery_scan_path).read_text())
    detection = production_detection(
        scan_metrics, candidate_rank=candidate_rank, candidate_population=candidate_population,
    )
    _, rho_grid = circular_distance_and_grid(
        detection, scan_metrics, response["velocity_response"]["linearized_covariance_px_day2"],
    )
    return response, rho_grid


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--discovery-scan", type=Path, required=True)
    parser.add_argument("--discovery-fits", type=Path, required=True)
    parser.add_argument("--gaia-cache", type=Path, required=True)
    parser.add_argument("--residual-cache", type=Path, required=True)
    parser.add_argument("--ephemeris-cache", type=Path, required=True)
    parser.add_argument("--candidate-rank", type=int, default=1)
    parser.add_argument("--candidate-population", default="consistency_filtered",
                        choices=["consistency_filtered", "scan_state"],
                        help="discovery candidate population; consistency_filtered falls back to scan_state when empty")
    parser.add_argument("--target-scan", action="append", required=True,
                        help="label=scan_metrics_path,fits_path; repeatable")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    target_specs = dict(parse_target_scan_spec(value) for value in args.target_scan)
    response_path = args.out.parent / "tracklet-response.json"
    _, rho_grid = infer_response_rho_grid(
        args.discovery_scan, args.discovery_fits, args.gaia_cache, args.residual_cache,
        args.ephemeris_cache, response_path, candidate_rank=args.candidate_rank,
        candidate_population=args.candidate_population,
    )
    immutable_response_path = content_addressed_copy(response_path, "tracklet-response")
    payload = evaluate_preexisting_scan_link(
        args.discovery_scan, args.discovery_fits, target_specs, args.ephemeris_cache,
        rho_grid, candidate_rank=args.candidate_rank, out_path=args.out,
        tracklet_response_path=immutable_response_path,
        candidate_population=args.candidate_population,
    )
    print(json.dumps({
        "chain_status": payload["chain_outcome"]["status"],
        "triage_status": None if payload["chain_quality"] is None else payload["chain_quality"]["triage_status"],
        "score": None if payload["selected_chain"] is None else payload["selected_chain"]["score"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
