"""Validate hierarchical moving-followup geometry on the truth-free TNO-2 chain."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

from astropy.io import fits
from astropy.wcs import WCS
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import blind_search
from moving_followup import angular_error_deg, prediction_envelope, propagate_detection, propagate_detection_two_body
from tess_ephemeris import TessEphemeris

SCHEMA = "astro-moving-followup-validation-v1"
EXPERIMENT = Path(__file__).resolve().parent
EPOCHS = {
    "s19": {
        "fits": EXPERIMENT / "sector19" / "tess-s0019-1-4_79.000000_39.000000_85x85_astrocut.fits",
        "scan_metrics": EXPERIMENT / "matched-filter-scan-metrics-s19.json",
    },
    "s59": {
        "fits": EXPERIMENT / "sector59" / "tess-s0059-1-4_82.093295_38.868677_85x85_astrocut.fits",
        "scan_metrics": EXPERIMENT / "matched-filter-scan-metrics-s59.json",
    },
    "s73": {
        "fits": EXPERIMENT / "sector73" / "tess-s0073-1-3_82.913834_38.817405_85x85_astrocut.fits",
        "scan_metrics": EXPERIMENT / "matched-filter-scan-metrics-s73.json",
    },
}


def load_wcs(path):
    with fits.open(path, memmap=True) as hdul:
        return WCS(hdul[2].header).celestial


def tangent_abs_error_deg(prediction, actual_ra_deg, actual_dec_deg):
    cos_dec = np.cos(np.radians(float(prediction["dec_deg"])))
    delta_ra = (float(actual_ra_deg) - float(prediction["ra_deg"]) + 180.0) % 360.0 - 180.0
    return [abs(delta_ra * cos_dec), abs(float(actual_dec_deg) - float(prediction["dec_deg"]))]


def compact_dump(payload, path):
    path.write_text(json.dumps(blind_search.json_ready(payload), sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")


def validate_chain_detection_lineage(chain_metrics, scan_metrics_path, scan_metrics, detection):
    """Reject a chain override whose s19 evidence does not match the bundled scan."""
    epoch_input = (chain_metrics.get("epoch_inputs") or {}).get("s19") or {}
    expected_scan_hash = epoch_input.get("scan_metrics_sha256")
    if expected_scan_hash:
        actual_scan_hash = hashlib.sha256(Path(scan_metrics_path).read_bytes()).hexdigest()
        if actual_scan_hash != expected_scan_hash:
            raise ValueError("chain override s19 scan-metrics hash does not match the bundled scan artifact")
    chain_position = chain_metrics["top_physical_chain"]["epoch_positions"]["s19"]
    position_error = max(
        abs(float(chain_position["x"]) - float(detection["x"])),
        abs(float(chain_position["y"]) - float(detection["y"])),
    )
    if position_error > 0.5:
        raise ValueError("chain override s19 position does not match the selected bundled scan detection")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(EXPERIMENT / "moving-followup-tno2-validation.json"))
    parser.add_argument("--chain", default=str(EXPERIMENT / "production-chain-validation-metrics.json"))
    parser.add_argument("--ephemeris-cache", default=str(EXPERIMENT / "tess-ephemeris-cache"))
    args = parser.parse_args()

    scan_metrics = {
        label: json.loads(paths["scan_metrics"].read_text(encoding="utf-8"))
        for label, paths in EPOCHS.items()
    }
    wcs = {label: load_wcs(paths["fits"]) for label, paths in EPOCHS.items()}
    target_epochs = {label: float(metrics["reference_epoch_btjd"]) for label, metrics in scan_metrics.items()}
    ephemeris = TessEphemeris.load_windows([
        (min(target_epochs.values()) + 2457000.0 - 15.0, max(target_epochs.values()) + 2457000.0 + 15.0)
    ], cache_dir=args.ephemeris_cache, step_hours=3.0, cache_only=False)

    chain_metrics = json.loads(Path(args.chain).read_text(encoding="utf-8"))
    chain = chain_metrics["top_physical_chain"]
    tangent_reference = chain_metrics["tangent_reference"]
    rank = int(chain["epoch_ranks"]["s19"])
    rows = scan_metrics["s19"].get("post_selection_candidate_matched_calibrations", [])
    detection = next((row for row in rows if int(row["rank"]) == rank), None)
    if detection is None:
        raise ValueError(f"s19 rank {rank} production candidate is missing")
    detection = {key: detection[key] for key in ("rank", "x", "y", "vx", "vy")}
    validate_chain_detection_lineage(
        chain_metrics, EPOCHS["s19"]["scan_metrics"], scan_metrics["s19"], detection,
    )

    truth, corrected_linear = propagate_detection(
        detection, scan_metrics["s19"], wcs["s19"], target_epochs, wcs, ephemeris, tangent_reference,
    )
    _, orbit_state_meta, corrected_orbit = propagate_detection_two_body(
        detection, scan_metrics["s19"], wcs["s19"], target_epochs, wcs, ephemeris, tangent_reference,
    )
    raw_metrics = dict(scan_metrics["s19"])
    raw_metrics["exact_observer_path"] = {
        **raw_metrics.get("exact_observer_path", {}),
        "linear_slope_px_day": [0.0, 0.0],
    }
    _, raw = propagate_detection(
        detection, raw_metrics, wcs["s19"], target_epochs, wcs, ephemeris, tangent_reference,
    )

    comparisons = {}
    for label in target_epochs:
        actual = chain["epoch_positions"][label]
        corrected_error = angular_error_deg(corrected_linear[label], actual["ra_deg"], actual["dec_deg"])
        orbit_error = angular_error_deg(corrected_orbit[label], actual["ra_deg"], actual["dec_deg"])
        raw_error = angular_error_deg(raw[label], actual["ra_deg"], actual["dec_deg"])
        pixel_scale = float(scan_metrics[label]["pixel_scale_deg"])
        comparisons[label] = {
            "production_chain_position": {"x": actual["x"], "y": actual["y"], "ra_deg": actual["ra_deg"], "dec_deg": actual["dec_deg"]},
            "corrected_linear_prediction": corrected_linear[label],
            "corrected_orbit_prediction": corrected_orbit[label],
            "raw_scan_prediction": raw[label],
            "corrected_linear_error_deg": corrected_error,
            "corrected_linear_error_px": corrected_error / pixel_scale,
            "corrected_orbit_error_deg": orbit_error,
            "corrected_orbit_error_px": orbit_error / pixel_scale,
            "raw_scan_error_deg": raw_error,
            "raw_scan_error_px": raw_error / pixel_scale,
            "corrected_linear_abs_error_px": [
                value / pixel_scale
                for value in tangent_abs_error_deg(corrected_linear[label], actual["ra_deg"], actual["dec_deg"])
            ],
            "corrected_orbit_abs_error_px": [
                value / pixel_scale
                for value in tangent_abs_error_deg(corrected_orbit[label], actual["ra_deg"], actual["dec_deg"])
            ],
            "linear_within_centered_85px_cutout": bool(max(
                value / pixel_scale
                for value in tangent_abs_error_deg(corrected_linear[label], actual["ra_deg"], actual["dec_deg"])
            ) <= 42.5),
            "orbit_within_centered_85px_cutout": bool(max(
                value / pixel_scale
                for value in tangent_abs_error_deg(corrected_orbit[label], actual["ra_deg"], actual["dec_deg"])
            ) <= 42.5),
        }
    envelope = prediction_envelope(
        detection, scan_metrics["s19"], wcs["s19"], target_epochs, wcs, ephemeris, tangent_reference,
        propagator="zero-radial-two-body",
    )
    payload = {
        "schema": SCHEMA,
        "orbit_state": orbit_state_meta,
        "source_chain": str(Path(args.chain).resolve()),
        "source_detection_epoch": "s19",
        "source_detection": detection,
        "tangent_reference": tangent_reference,
        "truth": truth,
        "comparisons": comparisons,
        "prediction_envelope": envelope,
        "interpretation": {
            "corrected_linear_geometry_feasible_for_85px_followup": bool(
                comparisons["s59"]["linear_within_centered_85px_cutout"] and comparisons["s73"]["linear_within_centered_85px_cutout"]
            ),
            "corrected_orbit_geometry_feasible_for_85px_followup": bool(
                comparisons["s59"]["orbit_within_centered_85px_cutout"] and comparisons["s73"]["orbit_within_centered_85px_cutout"]
            ),
            "raw_scan_coefficients_are_not_followup_ephemerides": bool(
                max(comparisons["s59"]["raw_scan_error_px"], comparisons["s73"]["raw_scan_error_px"]) > 42.5
            ),
            "note": "This validates geometric propagation only; scan-rate covariance, false-tracklet density, and followup acquisition cost remain separate mining-completeness questions.",
        },
        "limitations": [
            "the zero-radial-velocity two-body propagator is a circular-opposition triage model, not a fitted orbit or posterior",
            "the circular-opposition scan distance conflates heliocentric and geocentric/parallax distance at the approximately 1 AU level and is a scan-model distance, not an independent physical orbit posterior",
            "the uncertainty envelope uses independent configured perturbations rather than a measured scan velocity covariance",
        ],
    }
    compact_dump(payload, Path(args.out))
    print(json.dumps(payload["interpretation"], sort_keys=True), flush=True)
    print(args.out, flush=True)


if __name__ == "__main__":
    main()
