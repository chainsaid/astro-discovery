"""False-chain control scan-state linking through moving-followup candidates.

This is a production-artifact control, not an injected-truth recovery test: it
links the top discovery-scan candidates through the same followup candidate
lists used by the science linker and records the resulting chain-score
distribution. It does not use benchmark truth and cannot by itself produce a
formal all-sky false-alarm probability.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import blind_search  # noqa: E402
from moving_followup_execution_validation import (  # noqa: E402
    CHAIN,
    DISCOVERY_FITS,
    DISCOVERY_SCAN,
    MANIFEST as TILE_MANIFEST,
    PLAN,
    load_ephemeris_from_scan_caches,
    load_execution_candidates,
    load_wcs,
)
from moving_followup_link import production_candidates, score_multiepoch_candidates, sha256_file  # noqa: E402
from moving_followup_mosaic import compact_write, mosaic_execution_manifest_variant, validate_mosaic_plan_lineage  # noqa: E402
from moving_followup_mosaic_validation import MOSAIC_MANIFEST, SOURCE_MANIFEST, load_mosaic_candidates  # noqa: E402

EXPERIMENT = Path(__file__).resolve().parent
OUT = EXPERIMENT / "moving-followup-control-validation.json"


def default_control_output(scan_unit, mosaic_manifest_path=MOSAIC_MANIFEST):
    if scan_unit == "mosaic":
        variant = mosaic_execution_manifest_variant(mosaic_manifest_path)
        return EXPERIMENT / f"moving-followup-mosaic-control{variant}-validation.json"
    return EXPERIMENT / f"moving-followup-{scan_unit}-control-validation.json"


def compact_control_candidate(candidate):
    return {key: candidate[key] for key in (
        "rank", "x", "y", "vx", "vy", "raw_matched_filter_snr", "paper_consistency_passed",
    ) if key in candidate}


def compact_epoch_match(match):
    candidate = match["candidate"]
    return {
        "candidate": {key: candidate[key] for key in (
            "rank", "x", "y", "vx", "vy", "raw_matched_filter_snr", "paper_consistency_passed",
            "epoch_label", "window_index", "duplicate_member_count",
        ) if key in candidate},
        "score": match["score"],
        "position_residual_deg": match["residual"]["position_norm_deg"],
        "rate_residual_deg_day": match["residual"]["rate_norm_deg_day"],
    }


def load_control_inputs(scan_unit, plan_path=PLAN, mosaic_manifest_path=MOSAIC_MANIFEST, source_manifest_path=SOURCE_MANIFEST):
    chain_metrics = json.loads(CHAIN.read_text())
    tangent_reference = chain_metrics["tangent_reference"]
    plan = json.loads(Path(plan_path).read_text())
    if scan_unit == "mosaic":
        validate_mosaic_plan_lineage(plan_path, source_manifest_path)
        manifest, candidates_by_epoch, target_scans, target_wcs, scan_hashes, scan_sources, scan_unit_metadata, wcs_consistency = load_mosaic_candidates(
            mosaic_manifest_path, source_manifest_path, tangent_reference,
        )
        inputs = {
            "manifest_sha256": sha256_file(mosaic_manifest_path),
            "source_manifest_sha256": sha256_file(source_manifest_path),
        }
        scan_unit_metadata = {"mosaic_shapes": scan_unit_metadata, "wcs_consistency": wcs_consistency}
    elif scan_unit == "tile":
        manifest, candidates_by_epoch, target_scans, target_wcs, scan_hashes, _raw_counts, scan_sources = load_execution_candidates(
            TILE_MANIFEST, plan, tangent_reference,
        )
        inputs = {"manifest_sha256": sha256_file(TILE_MANIFEST)}
        scan_unit_metadata = {}
    else:
        raise ValueError(f"unknown scan unit {scan_unit!r}")
    return plan, manifest, candidates_by_epoch, target_scans, target_wcs, scan_hashes, scan_sources, inputs, scan_unit_metadata


def validate_controls(scan_unit="mosaic", top_n=10, plan_path=PLAN, out_path=None, mosaic_manifest_path=MOSAIC_MANIFEST, source_manifest_path=SOURCE_MANIFEST):
    if out_path is None:
        out_path = default_control_output(scan_unit, mosaic_manifest_path=mosaic_manifest_path)
    plan, manifest, candidates_by_epoch, target_scans, target_wcs, scan_hashes, scan_sources, input_hashes, scan_unit_metadata = load_control_inputs(
        scan_unit, plan_path=plan_path, mosaic_manifest_path=mosaic_manifest_path, source_manifest_path=source_manifest_path,
    )
    discovery_scan = json.loads(DISCOVERY_SCAN.read_text())
    discovery_wcs = load_wcs(DISCOVERY_FITS)
    discovery_candidates = production_candidates(discovery_scan, require_consistency=False)[:int(top_n)]
    ephemeris = load_ephemeris_from_scan_caches(
        [(discovery_scan, EXPERIMENT / "tess-ephemeris-cache"), *scan_sources], step_hours=3.0,
    )
    chain_metrics = json.loads(CHAIN.read_text())
    tangent_reference = chain_metrics["tangent_reference"]
    rows = []
    for candidate in discovery_candidates:
        try:
            chain = score_multiepoch_candidates(
                candidate, discovery_scan, discovery_wcs,
                candidates_by_epoch, target_scans, target_wcs,
                ephemeris, tangent_reference, plan["rho_grid_au"],
            )
            rows.append({
                "discovery_candidate": compact_control_candidate(candidate),
                "distance_au": chain["distance_au"],
                "score": chain["score"],
                "second_best_rho_score": chain.get("second_best_rho_score"),
                "nearest_alternative_chain_score": chain.get("nearest_alternative_chain_score"),
                "nearest_alternative_chain_score_ratio": chain.get("nearest_alternative_chain_score_ratio"),
                "epoch_matches": {
                    label: compact_epoch_match(match)
                    for label, match in chain["epoch_matches"].items()
                },
            })
        except (ValueError, StopIteration) as exc:
            rows.append({
                "discovery_candidate": compact_control_candidate(candidate),
                "error": str(exc),
            })
    scored = [row for row in rows if "score" in row]
    rank1 = next((row for row in scored if int(row["discovery_candidate"]["rank"]) == 1), None)
    nonrank1 = [row for row in scored if int(row["discovery_candidate"]["rank"]) != 1]
    payload = blind_search.json_ready({
        "schema": "astro-moving-followup-control-validation-v1",
        "scan_unit": scan_unit,
        "inputs": {
            "plan_sha256": sha256_file(plan_path),
            "discovery_scan_sha256": sha256_file(DISCOVERY_SCAN),
            "scan_metrics_sha256_by_epoch": scan_hashes,
            **input_hashes,
        },
        "execution": {
            "scan_unit": scan_unit,
            "top_n": int(top_n),
            "candidate_counts": {label: len(rows) for label, rows in candidates_by_epoch.items()},
            **scan_unit_metadata,
        },
        "controls": rows,
        "summary": {
            "discovery_candidates_tested": len(rows),
            "chains_scored": len(scored),
            "rank1_score": None if rank1 is None else rank1["score"],
            "nonrank1_min_score": None if not nonrank1 else min(row["score"] for row in nonrank1),
            "nonrank1_scores": [row["score"] for row in nonrank1],
            "rank1_to_best_nonrank1_score_ratio": (
                None if rank1 is None or not nonrank1 else min(row["score"] for row in nonrank1) / rank1["score"]
            ),
        },
        "limitations": [
            "production candidates are a fixed top-candidate list, so this is a conditional false-chain diagnostic rather than a complete scan-volume false-alarm probability",
            "the real TNO-2 remains in the followup backgrounds, so discovery rank 1 is a positive control rather than a false-chain control",
            "single-epoch paper-consistency status is carried explicitly but not used to suppress high-S/N control triggers; this is conservative because artifact-like candidates are still linked",
            "chain scores are empirical hierarchical-link residuals and are not yet a calibrated global detection statistic",
        ],
    })
    compact_write(payload, out_path)
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan-unit", choices=("tile", "mosaic"), default="mosaic")
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--mosaic-manifest", type=Path, default=MOSAIC_MANIFEST)
    parser.add_argument("--source-manifest", type=Path, default=SOURCE_MANIFEST)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    out_path = args.out or default_control_output(args.scan_unit, mosaic_manifest_path=args.mosaic_manifest)
    payload = validate_controls(
        args.scan_unit, args.top_n, args.plan, out_path,
        mosaic_manifest_path=args.mosaic_manifest, source_manifest_path=args.source_manifest,
    )
    print(json.dumps(payload["summary"], sort_keys=True))


if __name__ == "__main__":
    main()
