"""Validate truth-free cross-epoch linking through per-epoch mosaic scan units."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import blind_search  # noqa: E402
from cross_epoch_injection_recovery import tangent_rate_from_pixel_velocity  # noqa: E402
from moving_followup_execution_validation import load_ephemeris_from_scan_caches, load_wcs  # noqa: E402
from moving_followup_link import (  # noqa: E402
    angular_separation_deg,
    production_candidates,
    score_multiepoch_candidates,
    sha256_file,
    validate_scan_fits_lineage,
)
from moving_followup_link_validation import scan_ephemeris_window  # noqa: E402
from moving_followup_mosaic import compact_write, mosaic_execution_manifest_variant, validate_mosaic_plan_lineage, validate_mosaic_scan_lineage  # noqa: E402

EXPERIMENT = Path(__file__).resolve().parent
DISCOVERY_FITS = EXPERIMENT / "sector19" / "tess-s0019-1-4_79.000000_39.000000_85x85_astrocut.fits"
DISCOVERY_SCAN = EXPERIMENT / "matched-filter-scan-metrics-s19.json"
ORIGINAL_SCANS = {
    "s59": EXPERIMENT / "matched-filter-scan-metrics-s59.json",
    "s73": EXPERIMENT / "matched-filter-scan-metrics-s73.json",
}
PLAN = EXPERIMENT / "moving-followup-plan-tno2-validation.json"
CHAIN = EXPERIMENT / "production-chain-validation-metrics.json"
SOURCE_MANIFEST = EXPERIMENT / "moving-followup-execution" / "moving-followup-execution-manifest.json"
MOSAIC_MANIFEST = EXPERIMENT / "moving-followup-mosaic-execution" / "moving-followup-mosaic-execution-manifest.json"
OUT = EXPERIMENT / "moving-followup-mosaic-validation.json"


def public_candidate(candidate):
    return {key: candidate[key] for key in (
        "rank", "x", "y", "vx", "vy", "raw_matched_filter_snr", "paper_consistency_passed", "ra_deg", "dec_deg",
        "epoch_label", "window_index", "duplicate_member_count",
    ) if key in candidate}


def load_mosaic_candidates(manifest_path, source_manifest_path, tangent_reference):
    manifest = json.loads(Path(manifest_path).read_text())
    by_epoch = {}
    scan_metrics_by_epoch = {}
    wcs_by_epoch = {}
    scan_hashes = {}
    scan_sources = []
    mosaic_shapes = {}
    wcs_consistency = {}
    for scan_row in sorted(manifest["scans"], key=lambda row: row["epoch_label"]):
        label = scan_row["epoch_label"]
        metrics_path = Path(scan_row["scan_metrics_path"])
        validate_mosaic_scan_lineage(
            scan_row, manifest["epochs"][label], metrics_path,
            source_manifest_path=source_manifest_path, mosaic_manifest=manifest,
        )
        scan_metrics = json.loads(metrics_path.read_text())
        mosaic_fits = metrics_path.resolve().parent.parent / "mosaic-binned.fits"
        validate_scan_fits_lineage(scan_metrics, mosaic_fits)
        wcs = load_wcs(mosaic_fits)
        scan_metrics_by_epoch[label] = scan_metrics
        wcs_by_epoch[label] = wcs
        scan_hashes[label] = [scan_row["scan_metrics_sha256"]]
        mosaic_shapes[label] = manifest["epochs"][label]["shape"]
        wcs_consistency[label] = manifest["epochs"][label]["wcs_consistency"]
        scan_sources.append((scan_metrics, metrics_path.resolve().parent.parent / "tess-ephemeris-cache"))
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
                "scan_metrics_sha256": scan_row["scan_metrics_sha256"],
                "fits_sha256": scan_row["fits_sha256"],
                "duplicate_member_count": 1,
            })
        by_epoch[label] = rows
    return manifest, by_epoch, scan_metrics_by_epoch, wcs_by_epoch, scan_hashes, scan_sources, mosaic_shapes, wcs_consistency


def default_mosaic_validation_output(mosaic_manifest_path=MOSAIC_MANIFEST):
    variant = mosaic_execution_manifest_variant(mosaic_manifest_path)
    return EXPERIMENT / f"moving-followup-mosaic{variant}-validation.json"


def validate_mosaic_link(plan_path=PLAN, manifest_path=MOSAIC_MANIFEST, source_manifest_path=SOURCE_MANIFEST, out_path=None):
    if out_path is None:
        out_path = default_mosaic_validation_output(manifest_path)
    validate_mosaic_plan_lineage(plan_path, source_manifest_path)
    plan = json.loads(Path(plan_path).read_text())
    discovery_scan = json.loads(DISCOVERY_SCAN.read_text())
    discovery_fits_hash = validate_scan_fits_lineage(discovery_scan, DISCOVERY_FITS)
    discovery_wcs = load_wcs(DISCOVERY_FITS)
    chain_metrics = json.loads(CHAIN.read_text())
    tangent_reference = chain_metrics["tangent_reference"]
    manifest, candidates_by_epoch, target_scans, target_wcs, scan_hashes, execution_scan_sources, mosaic_shapes, wcs_consistency = load_mosaic_candidates(
        manifest_path, source_manifest_path, tangent_reference,
    )
    discovery_candidates = production_candidates(discovery_scan)
    discovery = next(row for row in discovery_candidates if int(row["rank"]) == 1)
    scan_sources = [(discovery_scan, EXPERIMENT / "tess-ephemeris-cache"), *execution_scan_sources]
    ephemeris = load_ephemeris_from_scan_caches(scan_sources, step_hours=3.0)
    chain = score_multiepoch_candidates(
        discovery, discovery_scan, discovery_wcs,
        candidates_by_epoch, target_scans, target_wcs,
        ephemeris, tangent_reference, plan["rho_grid_au"],
    )
    scorecard = {}
    for label, match in chain["epoch_matches"].items():
        actual = chain_metrics["top_physical_chain"]["epoch_positions"][label]
        separation = angular_separation_deg(
            {"ra_deg": match["candidate"]["ra_deg"], "dec_deg": match["candidate"]["dec_deg"]},
            {"ra_deg": actual["ra_deg"], "dec_deg": actual["dec_deg"]},
        )
        original_scan = json.loads(ORIGINAL_SCANS[label].read_text())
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
    payload = blind_search.json_ready({
        "schema": "astro-moving-followup-mosaic-validation-v1",
        "inputs": {
            "plan_sha256": sha256_file(plan_path),
            "mosaic_manifest_sha256": sha256_file(manifest_path),
            "source_manifest_sha256": sha256_file(source_manifest_path),
            "discovery_scan_sha256": sha256_file(DISCOVERY_SCAN),
            "discovery_fits_sha256": discovery_fits_hash,
            "chain_metrics_sha256": sha256_file(CHAIN),
            "scan_metrics_sha256_by_epoch": scan_hashes,
        },
        "execution": {
            "scan_count": len(manifest["scans"]),
            "scan_args": manifest.get("scan_args"),
            "epsf_solver_counts": dict(Counter(row.get("epsf_solver") for row in manifest["scans"])),
            "mosaic_shapes": mosaic_shapes,
            "tile_counts": {label: row["tile_count"] for label, row in manifest["epochs"].items()},
            "wcs_consistency": wcs_consistency,
            "candidate_counts": {label: len(rows) for label, rows in candidates_by_epoch.items()},
        },
        "discovery_candidate": discovery,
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
        "model_limitations": [
            "mosaic WCS is a single shifted tangent-plane approximation; per-tile consistency residuals are recorded and final-precision followup still requires stricter astrometric validation",
            "fast ePSF solving is explicit mining triage rather than strict final rank-revealing reanalysis",
            "this validation demonstrates truth-free linking through stitched scan units but does not itself calibrate completeness or false-alarm rate",
        ],
    })
    compact_write(payload, out_path)
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--mosaic-manifest", type=Path, default=MOSAIC_MANIFEST)
    parser.add_argument("--source-manifest", type=Path, default=SOURCE_MANIFEST)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    out_path = args.out or default_mosaic_validation_output(args.mosaic_manifest)
    payload = validate_mosaic_link(args.plan, args.mosaic_manifest, args.source_manifest, out_path)
    print(json.dumps({
        "score": payload["selected_chain"]["score"],
        "distance_au": payload["selected_chain"]["distance_au"],
        "positions_px": {label: row["position_error_px"] for label, row in payload["post_selection_chain_scorecard"].items()},
        "velocities": {label: row["velocity_error_px_day"] for label, row in payload["post_selection_chain_scorecard"].items()},
        "candidate_counts": payload["execution"]["candidate_counts"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
