"""Validate multi-window moving-followup execution and truth-free cross-epoch linking."""
import json
import sys
from collections import Counter
from pathlib import Path

from astropy.io import fits
from astropy.wcs import WCS

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import blind_search
from cross_epoch_injection_recovery import tangent_rate_from_pixel_velocity
from moving_followup_link import (
    angular_separation_deg,
    deduplicate_window_candidates,
    production_candidates,
    score_multiepoch_candidates,
    sha256_file,
    validate_scan_fits_lineage,
)
from moving_followup_link_validation import scan_ephemeris_window, validate_acquisition_lineage
from tess_ephemeris import TessEphemeris

EXPERIMENT = Path(__file__).resolve().parent
DISCOVERY_FITS = EXPERIMENT / "sector19" / "tess-s0019-1-4_79.000000_39.000000_85x85_astrocut.fits"
DISCOVERY_SCAN = EXPERIMENT / "matched-filter-scan-metrics-s19.json"
ORIGINAL_SCANS = {
    "s59": EXPERIMENT / "matched-filter-scan-metrics-s59.json",
    "s73": EXPERIMENT / "matched-filter-scan-metrics-s73.json",
}
PLAN = EXPERIMENT / "moving-followup-plan-tno2-validation.json"
CHAIN = EXPERIMENT / "production-chain-validation-metrics.json"
MANIFEST = EXPERIMENT / "moving-followup-execution" / "moving-followup-execution-manifest.json"
OUT = EXPERIMENT / "moving-followup-execution-validation.json"


def load_wcs(path):
    with fits.open(path, memmap=True) as hdul:
        return WCS(hdul[2].header).celestial


def compact_dump(payload, path):
    path.write_text(json.dumps(blind_search.json_ready(payload), sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")


def public_candidate(candidate):
    return {key: candidate[key] for key in (
        "rank", "x", "y", "vx", "vy", "raw_matched_filter_snr", "paper_consistency_passed", "ra_deg", "dec_deg",
        "epoch_label", "window_index", "duplicate_member_count",
    ) if key in candidate}


def load_ephemeris_from_scan_caches(scan_sources, step_hours=3.0):
    """Load scan-window ephemerides from the cache each scan actually used."""
    segments = []
    seen = set()
    for scan_metrics, cache_dir in scan_sources:
        window = scan_ephemeris_window(scan_metrics)
        key = (str(Path(cache_dir).resolve()), window, float(step_hours))
        if key in seen:
            continue
        seen.add(key)
        loaded = TessEphemeris.load_windows(
            [window], cache_dir=cache_dir, step_hours=step_hours, cache_only=True,
        )
        segments.extend(loaded.segments)
    return TessEphemeris(segments)


def load_execution_candidates(manifest_path, plan, tangent_reference):
    manifest = json.loads(Path(manifest_path).read_text())
    acquisitions = {
        (row["epoch_label"], int(row["window_index"])): row
        for row in manifest["acquisitions"]
    }
    by_epoch = {}
    scan_metrics_by_epoch = {}
    wcs_by_epoch = {}
    scan_hashes = {}
    scan_rows_by_epoch = {}
    for scan_row in manifest["scans"]:
        label = scan_row["epoch_label"]
        window_index = int(scan_row["window_index"])
        key = (label, window_index)
        acquisition = acquisitions[key]
        metrics_path = Path(scan_row["scan_metrics_path"])
        if sha256_file(metrics_path) != scan_row["scan_metrics_sha256"]:
            raise ValueError(f"execution scan metrics hash changed after manifest creation: {metrics_path}")
        scan_metrics = json.loads(metrics_path.read_text())
        if scan_metrics.get("fits_sha256") != acquisition["fits_sha256"]:
            raise ValueError(f"execution scan is not bound to its acquisition FITS: {metrics_path}")
        validate_acquisition_lineage(
            acquisition, plan, scan_metrics, acquisition["fits_path"], label, window_index,
        )
        wcs = load_wcs(acquisition["fits_path"])
        scan_metrics_by_epoch.setdefault(label, scan_metrics)
        scan_rows_by_epoch.setdefault(label, scan_row)
        wcs_by_epoch.setdefault(label, wcs)
        scan_hashes.setdefault(label, []).append(scan_row["scan_metrics_sha256"])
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
                "window_index": window_index,
                "scan_metrics_object": scan_metrics,
                "wcs_object": wcs,
                "scan_metrics_sha256": scan_row["scan_metrics_sha256"],
                "fits_sha256": acquisition["fits_sha256"],
            })
        by_epoch.setdefault(label, []).extend(rows)
    deduplicated = {
        label: deduplicate_window_candidates(rows)
        for label, rows in by_epoch.items()
    }
    raw_counts = {label: len(rows) for label, rows in by_epoch.items()}
    return manifest, deduplicated, scan_metrics_by_epoch, wcs_by_epoch, scan_hashes, raw_counts, scan_rows_by_epoch


def main():
    plan = json.loads(PLAN.read_text())
    discovery_scan = json.loads(DISCOVERY_SCAN.read_text())
    discovery_fits_hash = validate_scan_fits_lineage(discovery_scan, DISCOVERY_FITS)
    discovery_wcs = load_wcs(DISCOVERY_FITS)
    chain_metrics = json.loads(CHAIN.read_text())
    tangent_reference = chain_metrics["tangent_reference"]
    manifest, candidates_by_epoch, target_scans, target_wcs, scan_hashes, raw_counts, target_scan_rows = load_execution_candidates(MANIFEST, plan, tangent_reference)
    if manifest.get("plan_sha256") != sha256_file(PLAN):
        raise ValueError("moving-followup execution manifest does not match the current plan artifact")
    discovery_candidates = production_candidates(discovery_scan)
    discovery = next(row for row in discovery_candidates if int(row["rank"]) == 1)
    scan_sources = [(discovery_scan, EXPERIMENT / "tess-ephemeris-cache")]
    for label, scan in target_scans.items():
        metrics_path = Path(target_scan_rows[label]["scan_metrics_path"]).resolve()
        scan_sources.append((scan, metrics_path.parent.parent / "tess-ephemeris-cache"))
    ephemeris = load_ephemeris_from_scan_caches(scan_sources, step_hours=3.0)
    chain = score_multiepoch_candidates(
        discovery, discovery_scan, discovery_wcs,
        candidates_by_epoch, target_scans, target_wcs,
        ephemeris, tangent_reference, plan["rho_grid_au"],
    )

    # The original production chain is a post-selection regression scorecard only.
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
            "velocity_within_one_grid_step": bool(velocity_error <= 0.04),
        }

    payload = {
        "schema": "astro-moving-followup-execution-validation-v1",
        "inputs": {
            "plan_sha256": sha256_file(PLAN),
            "manifest_sha256": sha256_file(MANIFEST),
            "discovery_scan_sha256": sha256_file(DISCOVERY_SCAN),
            "discovery_fits_sha256": discovery_fits_hash,
            "chain_metrics_sha256": sha256_file(CHAIN),
            "scan_metrics_sha256_by_epoch": scan_hashes,
        },
        "execution": {
            "scan_count": len(manifest["scans"]),
            "scan_args": manifest.get("scan_args"),
            "epsf_solver_counts": dict(Counter(row.get("epsf_solver") for row in manifest["scans"])),
            "window_counts": {label: len(epoch["windows"]) for label, epoch in plan["epochs"].items()},
            "raw_candidate_counts": raw_counts,
            "deduplicated_candidate_counts": {label: len(rows) for label, rows in candidates_by_epoch.items()},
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
            "scan-state inversion is linear in heliocentric tangent motion and uses the explicit circular-triage rho grid rather than an orbital posterior",
            "multi-window deduplication is greedy and empirical; crowded-field duplicate fragmentation remains possible",
            "fast or strict scan preprocessing is recorded in each scan artifact; this validation links scan outputs but does not itself measure end-to-end injection completeness",
            "the multi-window link uses the scan top-candidate list without requiring single-epoch paper consistency, because partial-track movers near cutout edges can fail that fixed-field consistency test; cross-epoch spatial/rate consistency is the production filter here",
        ],
    }
    compact_dump(payload, OUT)
    print(json.dumps({
        "score": chain["score"],
        "distance_au": chain["distance_au"],
        "positions_px": {label: row["position_error_px"] for label, row in scorecard.items()},
        "velocities": {label: row["velocity_error_px_day"] for label, row in scorecard.items()},
        "candidate_counts": payload["execution"]["deduplicated_candidate_counts"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
