"""Validate truth-free moving-followup scan linking on the first acquired TNO-2 window."""
import json
import math
import sys
from pathlib import Path

from astropy.io import fits
from astropy.wcs import WCS

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import blind_search
from moving_followup_link import production_candidates, rank_target_candidates, sha256_file, validate_scan_fits_lineage
from tess_ephemeris import TessEphemeris

EXPERIMENT = Path(__file__).resolve().parent
DISCOVERY_FITS = EXPERIMENT / "sector19" / "tess-s0019-1-4_79.000000_39.000000_85x85_astrocut.fits"
DISCOVERY_SCAN = EXPERIMENT / "matched-filter-scan-metrics-s19.json"
TARGET_FITS = EXPERIMENT / "moving-followup-execution-test" / "s59-window0.fits"
TARGET_SCAN = EXPERIMENT / "moving-followup-scan-s59-window0-metrics.json"
ACQUISITION = EXPERIMENT / "moving-followup-acquisition-s59-window0.json"
PLAN = EXPERIMENT / "moving-followup-plan-tno2-validation.json"
CHAIN = EXPERIMENT / "production-chain-validation-metrics.json"
ORIGINAL_S59_SCAN = EXPERIMENT / "matched-filter-scan-metrics-s59.json"
OUT = EXPERIMENT / "moving-followup-link-tno2-validation.json"


def load_wcs(path):
    with fits.open(path, memmap=True) as hdul:
        return WCS(hdul[2].header).celestial


def normalized_shape_pair(value):
    if isinstance(value, (int, float)):
        return [int(value), int(value)]
    return [int(value[0]), int(value[1])]


def validate_acquisition_lineage(acquisition, plan, scan_metrics, fits_path, epoch_label, window_index):
    inputs = acquisition.get("inputs") or {}
    epoch_plan = plan["epochs"][epoch_label]
    window = epoch_plan["windows"][int(window_index)]
    checks = [
        inputs.get("epoch_label") == epoch_label,
        int(inputs.get("window_index", -1)) == int(window_index),
        int(inputs.get("sector", -1)) == int(scan_metrics["sector"]),
        normalized_shape_pair(inputs.get("size_px", [-1, -1])) == normalized_shape_pair(scan_metrics["cutout_shape"]),
        normalized_shape_pair(inputs.get("size_px", [-1, -1])) == normalized_shape_pair([
            epoch_plan.get("cutout_height_px", epoch_plan.get("cutout_size_px", -1)),
            epoch_plan.get("cutout_width_px", epoch_plan.get("cutout_size_px", -1)),
        ]),
        math.isclose(float(inputs.get("ra_deg", "nan")), float(window["center_ra_deg"]), rel_tol=0.0, abs_tol=1e-12),
        math.isclose(float(inputs.get("dec_deg", "nan")), float(window["center_dec_deg"]), rel_tol=0.0, abs_tol=1e-12),
        acquisition.get("fits_sha256") == sha256_file(fits_path),
    ]
    if not all(checks):
        raise ValueError("followup acquisition inputs or FITS bytes do not match the current planned window")


def scan_ephemeris_window(scan_metrics):
    reference_jd = float(scan_metrics["reference_epoch_btjd"]) + 2457000.0
    offsets = scan_metrics["time_offset_range_days"]
    half_span = max(abs(float(value)) for value in offsets) + 1.0
    return reference_jd - half_span, reference_jd + half_span


def compact_dump(payload, path):
    path.write_text(json.dumps(blind_search.json_ready(payload), sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")


def main():
    plan = json.loads(PLAN.read_text())
    discovery_scan = json.loads(DISCOVERY_SCAN.read_text())
    target_scan = json.loads(TARGET_SCAN.read_text())
    acquisition = json.loads(ACQUISITION.read_text())
    discovery_wcs = load_wcs(DISCOVERY_FITS)
    target_wcs = load_wcs(TARGET_FITS)
    discovery_fits_hash = validate_scan_fits_lineage(discovery_scan, DISCOVERY_FITS)
    target_fits_hash = validate_scan_fits_lineage(target_scan, TARGET_FITS)
    validate_acquisition_lineage(acquisition, plan, target_scan, TARGET_FITS, "s59", 0)

    discovery_candidates = production_candidates(discovery_scan)
    discovery = next(row for row in discovery_candidates if int(row["rank"]) == 1)
    target_candidates = production_candidates(target_scan)
    ephemeris = TessEphemeris.load_windows([
        scan_ephemeris_window(discovery_scan),
        scan_ephemeris_window(target_scan),
    ], cache_dir=EXPERIMENT / "tess-ephemeris-cache", step_hours=3.0, cache_only=True)
    chain_metrics = json.loads(CHAIN.read_text())
    tangent_reference = chain_metrics["tangent_reference"]
    ranked = rank_target_candidates(
        discovery, discovery_scan, discovery_wcs,
        target_candidates, target_scan, target_wcs,
        ephemeris, tangent_reference, plan["rho_grid_au"],
    )
    best = ranked[0]
    second_score = ranked[1]["match"]["score"] if len(ranked) > 1 else None

    # The production chain is used only after the truth-free ranking above as a regression scorecard.
    chain_position = chain_metrics["top_physical_chain"]["epoch_positions"]["s59"]
    expected_x, expected_y = target_wcs.world_to_pixel_values(chain_position["ra_deg"], chain_position["dec_deg"])
    position_error_px = float(((best["candidate"]["x"] - expected_x) ** 2 + (best["candidate"]["y"] - expected_y) ** 2) ** 0.5)
    original_scan = json.loads(ORIGINAL_S59_SCAN.read_text())
    chain_rank = int(chain_metrics["top_physical_chain"]["epoch_ranks"]["s59"])
    chain_detection = next(
        row for row in original_scan["post_selection_candidate_matched_calibrations"]
        if int(row["rank"]) == chain_rank
    )
    velocity_error_px_day = float(max(
        abs(best["candidate"]["vx"] - chain_detection["vx"]),
        abs(best["candidate"]["vy"] - chain_detection["vy"]),
    ))
    payload = {
        "schema": "astro-moving-followup-link-validation-v1",
        "inputs": {
            "plan_sha256": sha256_file(PLAN),
            "discovery_scan_sha256": sha256_file(DISCOVERY_SCAN),
            "discovery_fits_sha256": discovery_fits_hash,
            "target_scan_sha256": sha256_file(TARGET_SCAN),
            "acquisition_sha256": sha256_file(ACQUISITION),
            "target_fits_sha256": target_fits_hash,
            "chain_metrics_sha256": sha256_file(CHAIN),
            "original_s59_scan_sha256": sha256_file(ORIGINAL_S59_SCAN),
        },
        "discovery_candidate": discovery,
        "target_epoch": "s59",
        "target_window_index": 0,
        "evaluated_candidate_count": len(target_candidates),
        "ranked_candidates": [
            {
                "candidate": row["candidate"],
                "score": row["match"]["score"],
                "distance_au": row["match"]["distance_au"],
                "position_residual_deg": row["match"]["residual"]["position_norm_deg"],
                "rate_residual_deg_day": row["match"]["residual"]["rate_norm_deg_day"],
            }
            for row in ranked
        ],
        "selected_candidate": best["candidate"],
        "link_tolerances": best["match"]["tolerances"],
        "selection_margin": {
            "best_score": best["match"]["score"],
            "second_score": second_score,
            "second_to_best_score_ratio": None if not second_score else second_score / best["match"]["score"],
        },
        "post_selection_chain_scorecard": {
            "expected_x": float(expected_x),
            "expected_y": float(expected_y),
            "position_error_px": position_error_px,
            "velocity_error_px_day": velocity_error_px_day,
            "position_within_two_pixels": bool(position_error_px <= 2.0),
            "velocity_within_one_grid_step": bool(velocity_error_px_day <= 0.04),
        },
        "model_limitations": [
            "scan-state inversion is linear in heliocentric tangent motion and inherits the circular/scan distance grid rather than fitting an orbit",
            "the broad position tolerance absorbs nonlinear observer-path and zero-radial model residuals; the rate residual supplies most discrimination",
            "this validates one acquired sector-59 window only; multi-window deduplication and sector-73 execution remain open",
        ],
    }
    compact_dump(payload, OUT)
    print(json.dumps({
        "selected_rank": best["candidate"]["rank"],
        "best_score": best["match"]["score"],
        "score_ratio": payload["selection_margin"]["second_to_best_score_ratio"],
        "position_error_px": position_error_px,
        "velocity_error_px_day": velocity_error_px_day,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
