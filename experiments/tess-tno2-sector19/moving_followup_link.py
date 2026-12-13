"""Truth-free scan-state linking for moving-followup candidates."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from moving_followup import scan_truth_from_detection


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_scan_fits_lineage(scan_metrics, fits_path):
    actual = sha256_file(fits_path)
    expected = scan_metrics.get("fits_sha256")
    if expected != actual:
        raise ValueError("scan-metrics FITS hash does not match the input cutout bytes")
    return actual


def production_candidates(scan_metrics):
    rows = scan_metrics.get("post_selection_candidate_matched_calibrations") or []
    return [
        {key: row[key] for key in ("rank", "x", "y", "vx", "vy", "raw_matched_filter_snr")}
        for row in rows
        if (row.get("paper_consistency") or {}).get("passed")
    ]


def invert_scan_state(candidate, scan_metrics, wcs, ephemeris, tangent_reference, distance_au):
    detection = {key: candidate[key] for key in ("x", "y", "vx", "vy")}
    return scan_truth_from_detection(
        detection, scan_metrics, wcs, ephemeris, tangent_reference, distance_au=distance_au,
    )


def extrapolate_state(state, target_epoch_btjd):
    dt = float(target_epoch_btjd) - float(state["reference_epoch_btjd"])
    return {
        "xi_deg": state["heliocentric_reference_xi_deg"] + state["heliocentric_rate_xi_deg_day"] * dt,
        "eta_deg": state["heliocentric_reference_eta_deg"] + state["heliocentric_rate_eta_deg_day"] * dt,
        "vxi_deg_day": state["heliocentric_rate_xi_deg_day"],
        "veta_deg_day": state["heliocentric_rate_eta_deg_day"],
    }


def state_residual(discovery_state, target_state):
    epoch = float(target_state["reference_epoch_btjd"])
    predicted = extrapolate_state(discovery_state, epoch)
    position = [
        predicted["xi_deg"] - target_state["heliocentric_reference_xi_deg"],
        predicted["eta_deg"] - target_state["heliocentric_reference_eta_deg"],
    ]
    rate = [
        predicted["vxi_deg_day"] - target_state["heliocentric_rate_xi_deg_day"],
        predicted["veta_deg_day"] - target_state["heliocentric_rate_eta_deg_day"],
    ]
    return {
        "position_deg": position,
        "position_norm_deg": float(np.hypot(*position)),
        "rate_deg_day": rate,
        "rate_norm_deg_day": float(np.hypot(*rate)),
    }


def score_scan_pair(discovery_candidate, discovery_scan, discovery_wcs,
                    target_candidate, target_scan, target_wcs,
                    ephemeris, tangent_reference, rho_grid,
                    position_tolerance_deg=0.25, rate_tolerance_deg_day=0.0003):
    best = None
    for rho in rho_grid:
        discovery_state = invert_scan_state(
            discovery_candidate, discovery_scan, discovery_wcs, ephemeris, tangent_reference, float(rho),
        )
        target_state = invert_scan_state(
            target_candidate, target_scan, target_wcs, ephemeris, tangent_reference, float(rho),
        )
        residual = state_residual(discovery_state, target_state)
        score = (
            (residual["position_norm_deg"] / float(position_tolerance_deg)) ** 2
            + (residual["rate_norm_deg_day"] / float(rate_tolerance_deg_day)) ** 2
        )
        row = {
            "distance_au": float(rho),
            "score": float(score),
            "residual": residual,
            "discovery_state": discovery_state,
            "target_state": target_state,
        }
        if best is None or score < best["score"]:
            best = row
    best["tolerances"] = {
        "position_deg": float(position_tolerance_deg),
        "rate_deg_day": float(rate_tolerance_deg_day),
    }
    return best


def rank_target_candidates(discovery_candidate, discovery_scan, discovery_wcs,
                           target_candidates, target_scan, target_wcs,
                           ephemeris, tangent_reference, rho_grid, **kwargs):
    rows = []
    for candidate in target_candidates:
        match = score_scan_pair(
            discovery_candidate, discovery_scan, discovery_wcs,
            candidate, target_scan, target_wcs,
            ephemeris, tangent_reference, rho_grid, **kwargs
        )
        rows.append({"candidate": candidate, "match": match})
    return sorted(rows, key=lambda row: (row["match"]["score"], int(row["candidate"]["rank"])))
