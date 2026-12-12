"""Archive-validation adapters for screened mining candidates.

The first production adapter validates ranked chains in public ZTF images.  It
is deliberately downstream of candidate screening: known-object matches and
high-risk static artifacts are skipped before any image download cost is paid.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from .runner import sha256_file
from .screening import SCREENED_TRIAGE_SCHEMA

ZTF_ARCHIVE_SCHEMA = "astro-mining-ztf-archive-validation-v1"
ARCHIVE_INDEX_SCHEMA = "astro-mining-archive-validation-index-v1"
PRODUCTION_CHAIN_SCHEMA = "tno2-production-chain-validation-v2-truthfree"


def candidate_for_rank(triage: dict, physical_chain_rank: int) -> dict | None:
    matches = [
        row for row in triage.get("candidates", [])
        if int(row.get("physical_chain_rank", -1)) == int(physical_chain_rank)
    ]
    if len(matches) > 1:
        raise ValueError(f"triage contains duplicate physical chain rank {physical_chain_rank}")
    return matches[0] if matches else None


def screening_decision(candidate: dict | None) -> tuple[str, str]:
    """Return (action, reason) for an archive-validation request."""
    if candidate is None:
        return "skip", "requested physical chain is absent from screened triage"
    screening = candidate.get("screening", {}) or {}
    if screening.get("known_objects") == "known-object-match":
        return "skip", "candidate matches a known solar-system object across epochs"
    if screening.get("artifact_classification") == "static-or-time-asymmetric-artifact-risk":
        return "skip", "candidate-specific artifact screen is high risk"
    return "run", "candidate passed mandatory pre-archive screens"


def finite_float(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def summarize_ztf_metrics(metrics: dict, min_exposures_per_group: int = 3) -> dict:
    groups = metrics.get("groups", {}) or {}
    exposure_count = 0
    usable_groups = 0
    best_peak = None
    best_center = None
    rows = []
    for key in sorted(groups, key=lambda value: int(value) if str(value).lstrip("-").isdigit() else str(value)):
        group = groups[key] or {}
        count = int(group.get("exposure_count", 0) or 0)
        exposure_count += count
        scores = group.get("scores") or {}
        peak = scores.get("peak") or {}
        peak_z = finite_float(peak.get("z"))
        center_z = finite_float(scores.get("center_z"))
        if count >= int(min_exposures_per_group) and scores:
            usable_groups += 1
        row = {
            "group": str(key),
            "exposure_count": count,
            "center_z": center_z,
            "peak_z": peak_z,
            "peak_offset_px": [finite_float(peak.get("x")), finite_float(peak.get("y"))],
        }
        rows.append(row)
        if peak_z is not None and (best_peak is None or peak_z > best_peak["peak_z"]):
            best_peak = row
        if center_z is not None and (best_center is None or center_z > best_center["center_z"]):
            best_center = row
    return {
        "group_count": int(len(rows)),
        "usable_group_count": int(usable_groups),
        "exposure_count": int(exposure_count),
        "best_peak": best_peak,
        "best_center": best_center,
        "groups": rows,
    }


def write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")


def base_result(args, candidate, action, reason) -> dict:
    return {
        "schema": ZTF_ARCHIVE_SCHEMA,
        "mode": "screened physical-chain ZTF archive validation adapter",
        "status": action,
        "status_reason": reason,
        "candidate": None if candidate is None else {
            "triage_id": candidate.get("triage_id"),
            "physical_chain_rank": candidate.get("physical_chain_rank"),
            "chi2": candidate.get("chi2"),
            "epoch_ranks": candidate.get("epoch_ranks"),
        },
        "physical_chain_rank": int(args.physical_chain_rank),
        "window_epoch_label": args.window_epoch_label,
        "screened_triage": str(args.screened_triage),
        "chain_metrics": str(args.chain_metrics),
    }


def ztf_archive_main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--screened-triage", type=Path, required=True)
    parser.add_argument("--chain-metrics", type=Path, required=True)
    parser.add_argument("--physical-chain-rank", type=int, default=1)
    parser.add_argument("--window-epoch-label", required=True)
    parser.add_argument("--epoch", nargs=3, action="append", required=True, metavar=("LABEL", "FITS", "SCAN_METRICS"))
    parser.add_argument("--ztf-script", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="directory for ztf_validate outputs")
    parser.add_argument("--summary-out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--metadata-cache", type=Path, required=True)
    parser.add_argument("--window-pad-days", type=float, default=2.0)
    parser.add_argument("--filtercode", default="zr")
    parser.add_argument("--max-exposures-per-group", type=int, default=20)
    parser.add_argument("--min-exposures-per-group", type=int, default=3)
    parser.add_argument("--group-days", type=float, default=14.0)
    parser.add_argument("--metadata-size-deg", type=float, default=2.2)
    parser.add_argument("--size-arcsec", type=int, default=240)
    parser.add_argument("--max-seeing", type=float, default=2.5)
    parser.add_argument("--min-maglimit", type=float, default=20.0)
    args = parser.parse_args(argv)

    triage = json.loads(args.screened_triage.read_text(encoding="utf-8"))
    if triage.get("schema") != SCREENED_TRIAGE_SCHEMA:
        raise ValueError("ZTF archive validation requires the screened triage artifact")
    chain_metrics = json.loads(args.chain_metrics.read_text(encoding="utf-8"))
    if chain_metrics.get("schema") != PRODUCTION_CHAIN_SCHEMA:
        raise ValueError("ZTF archive validation requires a truth-free production chain artifact")
    screened_chain = (triage.get("source_chain_metrics") or {}).get("sha256")
    actual_chain_sha256 = sha256_file(args.chain_metrics)
    if screened_chain != actual_chain_sha256:
        raise ValueError("chain metrics do not match the screened triage source chain; rerun triage and screening before archive validation")
    candidate = candidate_for_rank(triage, args.physical_chain_rank)
    action, reason = screening_decision(candidate)
    result = base_result(args, candidate, "skipped" if action == "skip" else "requested", reason)
    if action == "skip":
        write_json(args.summary_out, result)
        print(json.dumps({"out": str(args.summary_out), "status": result["status"], "reason": reason}, separators=(",", ":")))
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, str(args.ztf_script),
        "--link-metrics", str(args.chain_metrics),
        "--physical-chain-rank", str(args.physical_chain_rank),
        "--window-epoch-label", args.window_epoch_label,
        "--window-pad-days", str(args.window_pad_days),
        "--out", str(args.out),
        "--cache", str(args.cache),
        "--metadata-cache", str(args.metadata_cache),
        "--filtercode", args.filtercode,
        "--max-exposures-per-group", str(args.max_exposures_per_group),
        "--min-exposures-per-group", str(args.min_exposures_per_group),
        "--group-days", str(args.group_days),
        "--metadata-size-deg", str(args.metadata_size_deg),
        "--size-arcsec", str(args.size_arcsec),
        "--max-seeing", str(args.max_seeing),
        "--min-maglimit", str(args.min_maglimit),
    ]
    for label, fits_path, metrics_path in args.epoch:
        command.extend(["--epoch", label, fits_path, metrics_path])
    completed = subprocess.run(command, check=False)
    metrics_path = args.out / "ztf-validation-metrics.json"
    if completed.returncode != 0 or not metrics_path.exists():
        result.update({
            "status": "failed",
            "status_reason": f"ztf_validate exited with status {completed.returncode} or did not write metrics",
            "returncode": int(completed.returncode),
        })
        write_json(args.summary_out, result)
        print(json.dumps({"out": str(args.summary_out), "status": "failed", "reason": result["status_reason"]}, separators=(",", ":")))
        return 0
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    summary = summarize_ztf_metrics(metrics, min_exposures_per_group=args.min_exposures_per_group)
    result.update({
        "status": "completed",
        "status_reason": "ztf_validate completed",
        "ztf_metrics": {
            "path": str(metrics_path),
            "sha256": sha256_file(metrics_path),
        },
        "jd_range": metrics.get("jd_range"),
        "automatic_window": metrics.get("automatic_window"),
        "summary": summary,
        "caveats": [
            "This is posterior-free chain-guided archival validation, not an independent blind archive discovery.",
            "Peak and center scores are empirical diagnostics; no formal archive false-alarm probability is assigned.",
        ],
    })
    write_json(args.summary_out, result)
    print(json.dumps({
        "out": str(args.summary_out),
        "status": "completed",
        "exposure_count": summary["exposure_count"],
        "best_peak_z": None if summary["best_peak"] is None else summary["best_peak"]["peak_z"],
    }, separators=(",", ":")))
    return 0


def build_archive_index(artifacts: list[tuple[str | Path, dict]]) -> dict:
    sources = []
    rows = []
    for path, payload in artifacts:
        if payload.get("schema") != ZTF_ARCHIVE_SCHEMA:
            raise ValueError(f"archive artifact has unsupported schema: {path}")
        source = {
            "path": str(path),
            "sha256": sha256_file(path),
        }
        sources.append(source)
        summary = payload.get("summary") or {}
        best_peak = summary.get("best_peak") or {}
        rows.append({
            "source_artifact_index": len(sources) - 1,
            "status": payload.get("status"),
            "status_reason": payload.get("status_reason"),
            "physical_chain_rank": payload.get("physical_chain_rank"),
            "window_epoch_label": payload.get("window_epoch_label"),
            "candidate": payload.get("candidate"),
            "exposure_count": summary.get("exposure_count"),
            "usable_group_count": summary.get("usable_group_count"),
            "best_peak_z": best_peak.get("peak_z"),
            "best_center_z": None if not summary.get("best_center") else summary["best_center"].get("center_z"),
            "jd_range": payload.get("jd_range"),
        })
    return {
        "schema": ARCHIVE_INDEX_SCHEMA,
        "mode": "compact archive-validation index for screened mining candidates; failed or skipped entries remain explicit",
        "source_artifacts": sources,
        "validation_count": int(len(rows)),
        "validations": rows,
    }


def archive_index_main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    artifacts = []
    for value in args.artifact:
        path = Path(value)
        artifacts.append((path, json.loads(path.read_text(encoding="utf-8"))))
    result = build_archive_index(artifacts)
    write_json(args.out, result)
    print(json.dumps({"out": str(args.out), "validation_count": result["validation_count"]}, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(ztf_archive_main())
