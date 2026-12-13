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


def production_candidates(scan_metrics, require_consistency=True):
    rows = scan_metrics.get("post_selection_candidate_matched_calibrations") or []
    selected = []
    for row in rows:
        passed = bool((row.get("paper_consistency") or {}).get("passed"))
        if require_consistency and not passed:
            continue
        selected.append({
            **{key: row[key] for key in ("rank", "x", "y", "vx", "vy", "raw_matched_filter_snr")},
            "paper_consistency_passed": passed,
        })
    return selected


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


def angular_separation_deg(first, second):
    cos_dec = np.cos(np.radians((first["dec_deg"] + second["dec_deg"]) / 2.0))
    delta_ra = (float(first["ra_deg"]) - float(second["ra_deg"]) + 180.0) % 360.0 - 180.0
    return float(np.hypot(delta_ra * cos_dec, float(first["dec_deg"]) - float(second["dec_deg"])))


def tangent_rate_components(candidate):
    rate = candidate.get("tangent_rate_deg_day")
    if rate is None:
        raise ValueError("candidate lacks tangent_rate_deg_day")
    return np.array(rate, dtype=float)


def deduplicate_window_candidates(candidates, position_tolerance_deg=0.03, rate_tolerance_deg_day=0.0004):
    """Greedily merge duplicate detections of one object in overlapping windows."""
    ordered = sorted(candidates, key=lambda row: -float(row.get("raw_matched_filter_snr", 0.0)))
    groups = []
    for candidate in ordered:
        rate = tangent_rate_components(candidate)
        match = None
        for group in groups:
            representative = group["representative"]
            if angular_separation_deg(candidate, representative) <= float(position_tolerance_deg):
                delta = np.linalg.norm(rate - tangent_rate_components(representative))
                if delta <= float(rate_tolerance_deg_day):
                    match = group
                    break
        if match is None:
            groups.append({"representative": candidate, "members": [candidate]})
        else:
            match["members"].append(candidate)
    rows = []
    for group in groups:
        representative = dict(group["representative"])
        representative["duplicate_member_count"] = len(group["members"])
        representative["duplicate_sources"] = [
            {"epoch_label": row.get("epoch_label"), "window_index": row.get("window_index"), "rank": row.get("rank")}
            for row in group["members"]
        ]
        rows.append(representative)
    return rows


def evaluate_chain_quality(chain, rho_grid, strong_score_max=25.0, min_alternative_ratio=2.0):
    """Heuristic triage diagnostics for a linked chain.

    The default score/ratio gates are positive-control triage thresholds informed
    by the TNO-2 mosaic regression and non-rank-1 false-chain controls; they are
    not a calibrated global false-alarm probability.
    """
    epoch_matches = chain.get("epoch_matches") or {}
    tolerances = chain.get("tolerances") or {}
    position_tolerance = float(tolerances.get("position_deg", 0.25))
    rate_tolerance = float(tolerances.get("rate_deg_day", 0.0003))
    position_sigma = []
    rate_sigma = []
    consistency_failed = []
    for label, match in sorted(epoch_matches.items()):
        residual = match.get("residual") or {}
        position_sigma.append(float(residual.get("position_norm_deg", 0.0)) / position_tolerance)
        rate_sigma.append(float(residual.get("rate_norm_deg_day", 0.0)) / rate_tolerance)
        if not bool((match.get("candidate") or {}).get("paper_consistency_passed")):
            consistency_failed.append(label)
    flags = []
    followup_epoch_count = len(epoch_matches)
    if followup_epoch_count < 2:
        flags.append("fewer_than_two_independent_followup_epochs")
    if consistency_failed:
        flags.append("followup_consistency_failed:" + ",".join(consistency_failed))
    rhos = sorted(float(row) for row in rho_grid)
    best_rho = float(chain.get("distance_au", 0.0))
    if rhos and (abs(best_rho - rhos[0]) <= 1e-9 or abs(best_rho - rhos[-1]) <= 1e-9):
        flags.append("distance_at_rho_grid_boundary")
    ratio = chain.get("nearest_alternative_chain_score_ratio")
    if ratio is None or float(ratio) < float(min_alternative_ratio):
        flags.append("weak_nearest_alternative_margin")
    score = chain.get("score")
    if score is None or float(score) > float(strong_score_max):
        flags.append("score_above_positive_control_triage_threshold")
    return {
        "triage_status": "unconfirmed_or_rejected" if flags else "reviewable_lead",
        "flags": flags,
        "followup_epoch_count": int(followup_epoch_count),
        "consistency_failed_epochs": consistency_failed,
        "max_position_sigma": None if not position_sigma else float(max(position_sigma)),
        "max_rate_sigma": None if not rate_sigma else float(max(rate_sigma)),
        "thresholds": {
            "strong_score_max": float(strong_score_max),
            "min_alternative_ratio": float(min_alternative_ratio),
        },
        "interpretation": (
            "heuristic triage using the TNO-2 positive control and non-rank-1 false-chain separation; "
            "not a calibrated global false-alarm probability"
        ),
    }


class NoCompleteChainError(ValueError):
    """Raised when at least one required epoch contributes no linkable candidate."""

    def __init__(self, missing_epochs=None):
        self.missing_epochs = tuple(missing_epochs or ())
        detail = (
            "missing candidates in epoch(s) " + ",".join(self.missing_epochs)
            if self.missing_epochs else "no complete multi-epoch candidate set was available"
        )
        super().__init__(detail)


def score_multiepoch_candidates(discovery_candidate, discovery_scan, discovery_wcs,
                                candidates_by_epoch, target_scans, target_wcs,
                                ephemeris, tangent_reference, rho_grid,
                                position_tolerance_deg=0.25, rate_tolerance_deg_day=0.0003):
    """Score epoch candidates under one shared rho hypothesis.

    At each rho the best candidate is selected independently within each epoch;
    the winning rho must minimize the sum across every required epoch. This avoids
    the hidden inconsistency of letting different epochs choose different distances.
    """
    missing_epochs = sorted(label for label, candidates in candidates_by_epoch.items() if not candidates)
    if missing_epochs:
        raise NoCompleteChainError(missing_epochs)
    best = None
    rho_score_curve = []
    for rho in rho_grid:
        discovery_state = invert_scan_state(
            discovery_candidate, discovery_scan, discovery_wcs, ephemeris, tangent_reference, float(rho),
        )
        epoch_matches = {}
        total = 0.0
        for label, candidates in candidates_by_epoch.items():
            epoch_best = None
            for candidate in candidates:
                candidate_scan = candidate.get("scan_metrics_object") or target_scans[label]
                candidate_wcs = candidate.get("wcs_object") or target_wcs[label]
                target_state = invert_scan_state(
                    candidate, candidate_scan, candidate_wcs, ephemeris, tangent_reference, float(rho),
                )
                residual = state_residual(discovery_state, target_state)
                score = (
                    (residual["position_norm_deg"] / float(position_tolerance_deg)) ** 2
                    + (residual["rate_norm_deg_day"] / float(rate_tolerance_deg_day)) ** 2
                )
                row = {"candidate": candidate, "score": float(score), "residual": residual, "target_state": target_state}
                if epoch_best is None or score < epoch_best["score"]:
                    epoch_best = row
            if epoch_best is None:
                epoch_matches = None
                break
            epoch_matches[label] = epoch_best
            total += epoch_best["score"]
        if epoch_matches is None:
            continue
        row = {
            "distance_au": float(rho),
            "score": float(total),
            "epoch_matches": epoch_matches,
            "tolerances": {
                "position_deg": float(position_tolerance_deg),
                "rate_deg_day": float(rate_tolerance_deg_day),
            },
        }
        rho_score_curve.append({"distance_au": float(rho), "score": float(total)})
        if best is None or total < best["score"]:
            best = row
    if best is None:
        raise NoCompleteChainError()

    # Candidate separation is measured at the winning distance by the nearest
    # chain that keeps every selected epoch except one and replaces that one with
    # the best other candidate. Replacing additional epochs can only add
    # nonnegative score, so the single-epoch minimum is the closest competitor.
    # This is conservative triage evidence, not a posterior odds ratio.
    best_rho = float(best["distance_au"])
    discovery_state = invert_scan_state(
        discovery_candidate, discovery_scan, discovery_wcs, ephemeris, tangent_reference, best_rho,
    )
    replacement_chains = []
    for label, match in best["epoch_matches"].items():
        selected = match["candidate"]
        alternative = None
        for candidate in candidates_by_epoch[label]:
            if candidate is selected:
                continue
            candidate_scan = candidate.get("scan_metrics_object") or target_scans[label]
            candidate_wcs = candidate.get("wcs_object") or target_wcs[label]
            target_state = invert_scan_state(
                candidate, candidate_scan, candidate_wcs, ephemeris, tangent_reference, best_rho,
            )
            residual = state_residual(discovery_state, target_state)
            score = (
                (residual["position_norm_deg"] / float(position_tolerance_deg)) ** 2
                + (residual["rate_norm_deg_day"] / float(rate_tolerance_deg_day)) ** 2
            )
            if alternative is None or score < alternative:
                alternative = float(score)
        if alternative is not None:
            replacement_chains.append({
                "replaced_epoch": label,
                "replacement_epoch_score": float(alternative),
                "retained_epoch_score": float(best["score"] - match["score"]),
                "score": float(best["score"] - match["score"] + alternative),
            })
    sorted_curve = sorted(rho_score_curve, key=lambda row: row["score"])
    best["rho_score_curve"] = rho_score_curve
    best["second_best_rho_score"] = float(sorted_curve[1]["score"]) if len(sorted_curve) > 1 else None
    nearest_alternative = min(replacement_chains, key=lambda row: row["score"], default=None)
    best["nearest_alternative_chain"] = nearest_alternative
    best["nearest_alternative_chain_score"] = (
        float(nearest_alternative["score"]) if nearest_alternative is not None else None
    )
    best["nearest_alternative_chain_score_ratio"] = (
        float(nearest_alternative["score"] / best["score"])
        if nearest_alternative is not None and best["score"] > 0.0 else None
    )
    return best
