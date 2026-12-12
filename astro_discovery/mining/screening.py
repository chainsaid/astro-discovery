"""Automated first-pass screening for mined moving-source candidates.

The screen is deliberately conservative: known-object ephemeris failures and
ambiguous artifact diagnostics remain explicit review states rather than being
treated as evidence for or against a candidate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from io import BytesIO
from pathlib import Path
from typing import Callable

import numpy as np
import re

import requests
from astropy.coordinates import SkyCoord
from astropy.io.votable import parse_single_table
from astropy.time import Time
import astropy.units as u

from .runner import sha256_file
from .triage import TRIAGE_SCHEMA

SCREENED_TRIAGE_SCHEMA = "astro-mining-candidate-triage-v2-screened"
SKYBOT_ENDPOINT = "https://ssp.imcce.fr/webservices/skybot/api/conesearch.php"
BTJD_JD_OFFSET = 2457000.0


def skybot_query_error(text: str) -> str | None:
    match = re.search(r'QUERY_STATUS["\']\s+value=["\']ERROR["\'][^>]*>(.*?)</', text, flags=re.IGNORECASE | re.DOTALL)
    if match is None:
        match = re.search(r'<[^>]*name=["\']QUERY_STATUS["\'][^>]*value=["\']ERROR["\'][^>]*>(.*?)</', text, flags=re.IGNORECASE | re.DOTALL)
    if match is None:
        if re.search(r'QUERY_STATUS["\']\s+value=["\']ERROR["\']', text, flags=re.IGNORECASE):
            return "IMCCE SkyBoT returned QUERY_STATUS=ERROR"
        return None
    detail = re.sub(r"<[^>]+>", " ", match.group(1))
    detail = " ".join(detail.split())[:300]
    if detail.lower().startswith("no solar system object was found"):
        return None
    return detail or "IMCCE SkyBoT returned QUERY_STATUS=ERROR"


def skybot_cache_key(ra_deg: float, dec_deg: float, epoch_jd: float, radius_arcsec: float, observer: str = "C57") -> str:
    payload = {
        "ra": round(float(ra_deg), 8),
        "dec": round(float(dec_deg), 8),
        "epoch": round(float(epoch_jd), 7),
        "radius": round(float(radius_arcsec), 4),
        "observer": str(observer),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:24]


def query_skybot_cone(
    ra_deg: float,
    dec_deg: float,
    epoch_jd: float,
    radius_arcsec: float,
    *,
    cache_dir: str | Path | None = None,
    timeout_seconds: float = 20.0,
    observer: str = "C57",
) -> list[dict]:
    """Query the current IMCCE SkyBoT cone endpoint and return parsed rows."""
    cache_path = None
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_path = cache_dir / f"skybot-{skybot_cache_key(ra_deg, dec_deg, epoch_jd, radius_arcsec, observer)}.xml"
    if cache_path is not None and cache_path.exists():
        text = cache_path.read_text(encoding="utf-8")
    else:
        response = requests.get(
            SKYBOT_ENDPOINT,
            params={
                "-ep": f"{float(epoch_jd):.8f}",
                "-ra": f"{float(ra_deg):.9f}",
                "-dec": f"{float(dec_deg):.9f}",
                "-rs": f"{float(radius_arcsec):.4f}",
                "-observer": str(observer),
                "-output": "all",
                "-mime": "votable",
                "-filter": "0",
                "-objFilter": "111",
                "-refsys": "EQJ2000",
            },
            timeout=float(timeout_seconds),
            headers={"User-Agent": "astro-discovery mining candidate screen"},
        )
        response.raise_for_status()
        text = response.text
    query_error = skybot_query_error(text)
    if query_error is not None:
        if cache_path is not None and cache_path.exists():
            cache_path.unlink()
        raise RuntimeError(f"IMCCE SkyBoT query failed: {query_error}")
    if cache_path is not None and not cache_path.exists():
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(text, encoding="utf-8")
    table = parse_single_table(BytesIO(text.encode("utf-8"))).to_table()
    if len(table) == 0:
        return []
    rows = []
    for row in table:
        rows.append({
            "number": None if str(row["num"]) in {"", "-"} else str(row["num"]),
            "name": str(row["name"]),
            "class": str(row["class"]),
            "magnitude_v": None if np.ma.is_masked(row["magV"]) else float(row["magV"]),
            "position_error_arcsec": float(row["errpos"]),
            "center_distance_arcsec": float(row["angdist"]),
            "ra_deg": float(row["_raj2000"]),
            "dec_deg": float(row["_decj2000"]),
            "ra_rate_arcsec_hour": float(row["dracosdec"]),
            "dec_rate_arcsec_hour": float(row["ddec"]),
            "geocentric_distance_au": float(row["dgeo"]),
            "heliocentric_distance_au": float(row["dhelio"]),
        })
    return rows


def angular_separation_arcsec(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    one = SkyCoord(float(ra1) * u.deg, float(dec1) * u.deg, frame="icrs")
    two = SkyCoord(float(ra2) * u.deg, float(dec2) * u.deg, frame="icrs")
    return float(one.separation(two).arcsec)


def _object_key(row: dict) -> str:
    return row["number"] or row["name"]


def known_object_assessment(
    epoch_positions: dict,
    scan_metrics: dict[str, dict],
    *,
    radius_arcsec: float = 30.0,
    min_epoch_matches: int = 2,
    cache_dir: str | Path | None = None,
    timeout_seconds: float = 20.0,
    observer: str = "C57",
    queryer: Callable[..., list[dict]] | None = None,
) -> dict:
    """Crossmatch chain positions with time-dependent SkyBoT ephemerides."""
    queryer = queryer or query_skybot_cone
    required_matches = max(1, int(min_epoch_matches))
    if len(epoch_positions) < required_matches:
        return {
            "status": "insufficient-epochs",
            "service": "IMCCE SkyBoT cone search",
            "radius_arcsec": float(radius_arcsec),
            "required_epoch_matches": int(required_matches),
            "consistent_matches": [],
            "epoch_results": [],
            "errors": [],
            "limitation": "The field has fewer linked epochs than the configured recurrent-match requirement; known-object screening is incomplete rather than weakened.",
        }
    epoch_rows = []
    grouped: dict[str, dict] = {}
    errors = []
    for label in sorted(epoch_positions):
        position = epoch_positions[label]
        metrics = scan_metrics.get(label)
        if metrics is None or "reference_epoch_btjd" not in metrics:
            errors.append({"epoch": label, "error": "missing scan reference epoch"})
            continue
        epoch_jd = float(Time(BTJD_JD_OFFSET + float(metrics["reference_epoch_btjd"]), format="jd", scale="tdb").utc.jd)
        try:
            rows = queryer(
                float(position["ra_deg"]), float(position["dec_deg"]), epoch_jd, float(radius_arcsec),
                cache_dir=cache_dir, timeout_seconds=timeout_seconds, observer=observer,
            )
        except Exception as exc:  # network/catalog failures must stay explicit
            errors.append({"epoch": label, "error": f"{type(exc).__name__}: {exc}"})
            continue
        matches = []
        for row in rows:
            separation = row.get("center_distance_arcsec")
            if separation is None or not np.isfinite(separation):
                separation = angular_separation_arcsec(
                    position["ra_deg"], position["dec_deg"], row["ra_deg"], row["dec_deg"]
                )
            if float(separation) <= float(radius_arcsec):
                match = dict(row)
                match["separation_arcsec"] = float(separation)
                matches.append(match)
                key = _object_key(row)
                grouped.setdefault(key, {"object": row, "epochs": [], "min_separation_arcsec": math.inf})
                grouped[key]["epochs"].append(label)
                grouped[key]["min_separation_arcsec"] = min(
                    float(grouped[key]["min_separation_arcsec"]), float(separation)
                )
        epoch_rows.append({
            "epoch": label,
            "epoch_jd": float(epoch_jd),
            "query_radius_arcsec": float(radius_arcsec),
            "match_count": int(len(matches)),
            "matches": matches[:5],
        })
    consistent = []
    for key, row in grouped.items():
        epochs = sorted(set(row["epochs"]))
        if len(epochs) >= required_matches:
            consistent.append({
                "object_key": key,
                "name": row["object"]["name"],
                "number": row["object"]["number"],
                "class": row["object"]["class"],
                "epoch_count": int(len(epochs)),
                "epochs": epochs,
                "min_separation_arcsec": float(row["min_separation_arcsec"]),
                "magnitude_v": row["object"]["magnitude_v"],
                "heliocentric_distance_au": row["object"]["heliocentric_distance_au"],
            })
    consistent.sort(key=lambda row: (row["min_separation_arcsec"], row["object_key"]))
    successful_epochs = len(epoch_rows)
    if consistent:
        status = "known-object-match"
    elif errors and successful_epochs == 0:
        status = "unavailable"
    elif errors:
        status = "partial-no-consistent-match"
    elif any(row["match_count"] for row in epoch_rows):
        status = "nearby-objects-no-consistent-match"
    else:
        status = "clear"
    return {
        "status": status,
        "service": "IMCCE SkyBoT cone search",
        "radius_arcsec": float(radius_arcsec),
        "required_epoch_matches": int(required_matches),
        "consistent_matches": consistent,
        "epoch_results": epoch_rows,
        "errors": errors,
        "limitation": "SkyBoT is a catalog/ephemeris screen, not proof of nonexistence; newly discovered or poorly constrained objects can be absent or positionally offset.",
    }


def _finite_ratio(numerator, denominator) -> float | None:
    try:
        numerator = float(numerator)
        denominator = float(denominator)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(numerator) or not np.isfinite(denominator) or denominator == 0.0:
        return None
    return float(numerator / denominator)


def calibration_row(scan_metrics: dict, rank: int) -> dict | None:
    for row in scan_metrics.get("post_selection_candidate_matched_calibrations", []) or []:
        if int(row.get("rank", -1)) == int(rank):
            return row
    return None


def artifact_assessment(
    candidate: dict,
    scan_metrics: dict[str, dict],
    *,
    max_stationary_fraction: float = 0.6,
    max_reversed_fraction: float = 0.6,
    min_random_path_score: float = 3.0,
    min_same_path_local_score: float = 3.0,
    edge_margin_px: float = 2.0,
) -> dict:
    """Candidate-specific static/systematic artifact heuristics from scan calibrations."""
    epoch_rows = []
    flags = []
    missing = []
    stationary_values = []
    reversed_values = []
    random_scores = []
    local_scores = []
    for label in sorted(candidate.get("epoch_positions", {})):
        position = candidate["epoch_positions"][label]
        rank = candidate.get("epoch_ranks", {}).get(label)
        metrics = scan_metrics.get(label) or {}
        row = calibration_row(metrics, rank) if rank is not None else None
        if row is None:
            missing.append(label)
            continue
        fixed = row.get("fixed_trial", {}) or {}
        raw = fixed.get("raw_matched_filter_snr")
        stationary_fraction = _finite_ratio(fixed.get("stationary_raw_snr"), raw)
        reversed_fraction = _finite_ratio(fixed.get("reversed_time_raw_snr"), raw)
        random_score = row.get("random_path_score")
        local_score = row.get("same_path_local_score")
        shape = metrics.get("cutout_shape") or [None, None]
        margin = float(metrics.get("margin_px", metrics.get("search_domain", {}).get("margin_px", 8.0)))
        edge_distance = None
        if len(shape) == 2 and all(value is not None for value in shape):
            edge_distance = min(
                float(position["x"]) - margin,
                float(position["y"]) - margin,
                float(shape[1]) - margin - float(position["x"]),
                float(shape[0]) - margin - float(position["y"]),
            )
            if edge_distance < float(edge_margin_px):
                flags.append(f"near-frame-edge:{label}")
        epoch_rows.append({
            "epoch": label,
            "rank": int(rank),
            "raw_matched_filter_snr": None if raw is None else float(raw),
            "stationary_fraction_of_raw": stationary_fraction,
            "reversed_time_fraction_of_raw": reversed_fraction,
            "random_path_score": None if random_score is None else float(random_score),
            "same_path_local_score": None if local_score is None else float(local_score),
            "edge_distance_from_scan_interior_px": edge_distance,
        })
        if stationary_fraction is not None:
            stationary_values.append(stationary_fraction)
        if reversed_fraction is not None:
            reversed_values.append(reversed_fraction)
        if random_score is not None and np.isfinite(random_score):
            random_scores.append(float(random_score))
        if local_score is not None and np.isfinite(local_score):
            local_scores.append(float(local_score))
    max_stationary = max(stationary_values, default=None)
    max_reversed = max(reversed_values, default=None)
    min_random = min(random_scores, default=None)
    min_local = min(local_scores, default=None)
    if missing:
        classification = "incomplete-calibration"
        flags.extend(f"missing-artifact-calibration:{label}" for label in missing)
    elif max_stationary is not None and max_stationary >= float(max_stationary_fraction):
        classification = "static-or-time-asymmetric-artifact-risk"
        flags.append("high-stationary-or-reversed-time-fraction")
    elif max_reversed is not None and max_reversed >= float(max_reversed_fraction):
        classification = "static-or-time-asymmetric-artifact-risk"
        flags.append("high-stationary-or-reversed-time-fraction")
    elif (
        (min_random is not None and min_random < float(min_random_path_score))
        or (min_local is not None and min_local < float(min_same_path_local_score))
    ):
        classification = "control-weak-moving-candidate"
        flags.append("weak-candidate-specific-control-score")
    else:
        classification = "moving-source-consistent"
    return {
        "classification": classification,
        "max_stationary_fraction_of_raw": max_stationary,
        "max_reversed_time_fraction_of_raw": max_reversed,
        "min_random_path_score": min_random,
        "min_same_path_local_score": min_local,
        "thresholds": {
            "max_stationary_fraction": float(max_stationary_fraction),
            "max_reversed_fraction": float(max_reversed_fraction),
            "min_random_path_score": float(min_random_path_score),
            "min_same_path_local_score": float(min_same_path_local_score),
        },
        "epochs": epoch_rows,
        "flags": flags,
        "limitation": "These are candidate-specific empirical diagnostics, not a trained artifact classifier or a formal false-alarm probability.",
    }


def scan_control_context(candidate: dict, scan_metrics: dict[str, dict]) -> dict:
    rows = []
    margins = []
    for label, position in sorted(candidate.get("epoch_positions", {}).items()):
        z = position.get("z")
        controls = (scan_metrics.get(label) or {}).get("time_controls") or {}
        control_maxima = {}
        for name in ("reversed_time", "permuted_time"):
            top = (controls.get(name) or {}).get("top") or []
            finite = [row.get("z") for row in top if row.get("z") is not None and np.isfinite(row.get("z"))]
            control_maxima[name] = max(finite, default=None)
        finite_controls = [value for value in control_maxima.values() if value is not None]
        control_max = max(finite_controls, default=None)
        margin = None if z is None or control_max is None else float(z - control_max)
        if margin is not None:
            margins.append(margin)
        rows.append({
            "epoch": label,
            "candidate_z": z,
            "control_max_z": control_max,
            "control_margin_z": margin,
            **{f"{name}_max_z": value for name, value in control_maxima.items()},
        })
    return {
        "epochs": rows,
        "min_control_margin_z": min(margins, default=None),
        "limitation": "Scan time-control maxima are empirical whole-scan diagnostics, not matched local false-alarm probabilities.",
    }


def screen_triage(
    triage: dict,
    scan_metrics: dict[str, dict],
    scan_metric_paths: dict[str, str | Path],
    *,
    radius_arcsec: float = 30.0,
    min_epoch_matches: int = 2,
    cache_dir: str | Path | None = None,
    timeout_seconds: float = 20.0,
    observer: str = "C57",
    queryer: Callable[..., list[dict]] | None = None,
    artifact_options: dict | None = None,
) -> dict:
    if triage.get("schema") != TRIAGE_SCHEMA:
        raise ValueError("candidate screening requires the unscreened triage artifact")
    artifact_options = artifact_options or {}
    result = dict(triage)
    result["schema"] = SCREENED_TRIAGE_SCHEMA
    result["mode"] = "screened truth-free candidate triage queue; known-object and artifact states are automated first-pass diagnostics"
    result["scan_metric_sources"] = {
        label: {"path": str(path), "sha256": sha256_file(path)}
        for label, path in sorted(scan_metric_paths.items())
    }
    candidates = []
    for candidate in triage.get("candidates", []):
        row = dict(candidate)
        known = known_object_assessment(
            row.get("epoch_positions", {}), scan_metrics,
            radius_arcsec=radius_arcsec,
            min_epoch_matches=min_epoch_matches,
            cache_dir=cache_dir,
            timeout_seconds=timeout_seconds,
            observer=observer,
            queryer=queryer,
        )
        artifact = artifact_assessment(row, scan_metrics, **artifact_options)
        controls = scan_control_context(row, scan_metrics)
        flags = list(row.get("flags", []))
        flags = [flag for flag in flags if flag not in {"known-object-screen-not-run"}]
        if known["status"] == "known-object-match":
            flags.append("known-object-match")
        elif known["status"] in {"unavailable", "partial-no-consistent-match", "insufficient-epochs"}:
            flags.append("known-object-screen-incomplete")
        elif known["status"] == "nearby-objects-no-consistent-match":
            flags.append("nearby-known-objects-no-consistent-match")
        flags.extend(artifact["flags"])
        row["screening"] = {
            "known_objects": known["status"],
            "artifact_classification": artifact["classification"],
        }
        row["screening_details"] = {
            "known_objects": known,
            "artifacts": artifact,
            "scan_time_controls": controls,
        }
        row["flags"] = list(dict.fromkeys(flags))
        candidates.append(row)
    result["candidates"] = candidates
    result["screening_contract"] = {
        "known_object_radius_arcsec": float(radius_arcsec),
        "known_object_min_epoch_matches": int(min_epoch_matches),
        "known_object_service": "IMCCE SkyBoT",
        "known_object_observer": str(observer),
        "artifact_screen": "candidate-specific stationary/reversed-time/control heuristics",
        "review_semantics": "screen failures and unavailable external queries remain explicit; no candidate is silently rejected",
    }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--triage", type=Path, required=True)
    parser.add_argument("--scan-metrics", nargs=2, action="append", required=True, metavar=("LABEL", "PATH"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--known-object-radius-arcsec", type=float, default=30.0)
    parser.add_argument("--known-object-min-epoch-matches", type=int, default=2)
    parser.add_argument("--skybot-cache-dir", type=Path, default=None)
    parser.add_argument("--skybot-timeout-seconds", type=float, default=20.0)
    parser.add_argument("--observer", default="C57")
    parser.add_argument("--artifact-max-stationary-fraction", type=float, default=0.6)
    parser.add_argument("--artifact-max-reversed-fraction", type=float, default=0.6)
    parser.add_argument("--artifact-min-random-path-score", type=float, default=3.0)
    parser.add_argument("--artifact-min-same-path-local-score", type=float, default=3.0)
    args = parser.parse_args(argv)
    triage = json.loads(args.triage.read_text(encoding="utf-8"))
    scan_metric_paths = {label: Path(path) for label, path in args.scan_metrics}
    scan_metrics = {
        label: json.loads(path.read_text(encoding="utf-8"))
        for label, path in scan_metric_paths.items()
    }
    result = screen_triage(
        triage, scan_metrics, scan_metric_paths,
        radius_arcsec=args.known_object_radius_arcsec,
        min_epoch_matches=args.known_object_min_epoch_matches,
        cache_dir=args.skybot_cache_dir,
        timeout_seconds=args.skybot_timeout_seconds,
        observer=args.observer,
        artifact_options={
            "max_stationary_fraction": args.artifact_max_stationary_fraction,
            "max_reversed_fraction": args.artifact_max_reversed_fraction,
            "min_random_path_score": args.artifact_min_random_path_score,
            "min_same_path_local_score": args.artifact_min_same_path_local_score,
        },
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(args.out), "candidate_count": len(result.get("candidates", []))}, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
