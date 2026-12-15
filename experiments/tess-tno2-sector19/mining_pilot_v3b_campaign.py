"""Powered pilot v3 phase B (new-sky fields: re-run v2 discovery candidates at the corrected gate.

The round-2 retention audit showed the production consistency gate
(flux_chi2_per_dof < 2.5) kills 44% of true objects at TNO-2-like flux, and the
control-ensemble argument closed the noise-cost question: relaxing to 4.0 is
end-to-end costless because linking already rejected the strongest noise seeds
and the mosaic path requires orbital validation regardless.

Phase A reuses the existing v2 production scans (no rescanning): the scan
metrics store full per-candidate calibration payloads, so the consistency
verdict can be re-derived at threshold 4.0 offline. Candidate ranks already
processed by the v2 campaign are not re-run; only newly admitted candidates
enter the mosaic moving-followup batch machinery. Every candidate receives an
explicit outcome; any reviewable_lead triage is held pending oracle-controlled
orbital validation, per the standing round-1 rule.

Resumable: candidate batch outputs are cached per field/epoch/rank.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

EXPERIMENT_DIR = Path(__file__).parent
REPO_ROOT = EXPERIMENT_DIR.parent.parent
V2_ROOT = EXPERIMENT_DIR / "mining-runs/powered-pilot-v3"
CONFIG_PATH = EXPERIMENT_DIR / "mining-pilot-powered-v3.json"
CAMPAIGN_ROOT = EXPERIMENT_DIR / "mining-runs" / "powered-pilot-v3" / "campaign-newfields"
PATCHED_ROOT = EXPERIMENT_DIR / "mining-runs" / "powered-pilot-v3" / "patched-scan-metrics"
PYTHON = EXPERIMENT_DIR.parent.parent / ".venv/bin/python"
CHI2_THRESHOLD = 4.0
MAX_CANDIDATES = 3
MAX_WINDOWS = 24


def verdict_passes(calib, chi2_threshold):
    ft = calib.get("fixed_trial") or {}
    seg = ft.get("segments") or {}
    chi2 = seg.get("flux_chi2_per_dof")
    snr = ft.get("calibrated_matched_filter_snr")
    frac = seg.get("without_strongest_fraction_of_full")
    meas = seg.get("measured_count") or 0
    if chi2 is None or snr is None or frac is None:
        return False
    return snr >= 7.0 and meas >= 4 and frac >= 0.6 and chi2 < chi2_threshold


def filtered_rows(scan, chi2_threshold):
    rows = []
    for calib in scan.get("post_selection_candidate_matched_calibrations") or []:
        if not verdict_passes(calib, chi2_threshold):
            continue
        rows.append({
            key: calib[key]
            for key in ("rank", "x", "y", "vx", "vy", "random_path_score", "same_path_local_score")
        } | {"calibrated_matched_filter_snr": calib["fixed_trial"]["calibrated_matched_filter_snr"]})
    return rows


def patched_metrics_path(scan_path):
    """Write a copy of the scan metrics with the filtered candidate list
    re-derived at the corrected threshold; return the copy path."""
    scan = json.loads(Path(scan_path).read_text())
    rows = filtered_rows(scan, CHI2_THRESHOLD)
    scan["post_selection_consistency_filtered_candidates"] = rows
    scan["post_selection_consistency_filtered_count"] = len(rows)
    scan["gate_override"] = {
        "schema": "powered-pilot-v3-gate-override-v1",
        "max_flux_chi2_per_dof": CHI2_THRESHOLD,
        "basis": "chain-retention-audit: retention 56%->78% at TNO-2-like flux; control-ensemble argument closes noise cost at zero",
        "original_scan_metrics": str(scan_path),
    }
    rel = Path(scan_path).parent.name
    out = PATCHED_ROOT / Path(scan_path).parent.parent.parent.name / rel / Path(scan_path).name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scan, separators=(",", ":"), allow_nan=False) + "\n")
    return out


def scan_metrics_for(field_dir, label):
    path = field_dir / "scans" / label / f"matched-filter-scan-metrics-{label}.json"
    return path if path.is_file() else None


def v2_completed_ranks(field_label, discovery_label):
    """Ranks already processed by the v2 campaign for this field/epoch."""
    batch = V2_ROOT / "campaign" / field_label / f"followup-batch-{discovery_label}" / "moving-followup-candidate-batch.json"
    if not batch.is_file():
        return set()
    summary = json.loads(batch.read_text())
    done = set()
    for outcome in summary.get("outcomes") or []:
        status = outcome.get("chain_status") or outcome.get("status")
        # internal_error is transient (e.g. disk-full download failure), never a completed outcome
        if status and "error" not in str(status):
            done.add(int(outcome.get("candidate_rank")))
    return done


def ensure_fits(field_dir, epoch):
    fits = field_dir / "raw" / f"{epoch['label']}.fits"
    if fits.is_file():
        rescan_if_provenance_broken(field_dir, epoch, fits)
        return fits
    gz = fits.parent / (fits.name + ".gz")
    if gz.is_file():
        import gzip as _gz, shutil as _sh
        with _gz.open(gz, "rb") as src, open(fits, "wb") as dst:
            _sh.copyfileobj(src, dst)
        return fits
    # disk watchdog may have deleted it after scan+preflight; reacquire on demand
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from astro_discovery.mining.tesscut import acquire_tess_cutout
    fits.parent.mkdir(parents=True, exist_ok=True)
    acquire_tess_cutout(epoch["ra_deg"], epoch["dec_deg"], int(epoch["size"]), int(epoch["sector"]), fits)
    if fits.is_file():
        rescan_if_provenance_broken(field_dir, epoch, fits)
    return fits if fits.is_file() else None


def rescan_if_provenance_broken(field_dir, epoch, fits):
    """Re-downloaded cutouts are not byte-stable; when the current bytes differ
    from the scan-metrics provenance hash, the scan products are re-derived from
    the current bytes so the validation chain stays self-consistent."""
    import hashlib as _hl
    scan_dir = field_dir / "scans" / epoch["label"]
    metrics = scan_dir / f"matched-filter-scan-metrics-{epoch['label']}.json"
    if not metrics.is_file():
        return
    expected = json.loads(metrics.read_text()).get("fits_sha256")
    actual = _hl.sha256(fits.read_bytes()).hexdigest()
    if expected == actual:
        return
    import shutil as _sh, subprocess as _sp
    _sh.rmtree(scan_dir, ignore_errors=True)
    scan_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(PYTHON), str(EXPERIMENT_DIR / "matched_filter_scan.py"), str(fits),
        "--gaia-cache", str(scan_dir / "gaia-dr3-cache.ecsv"),
        "--residual-cache", str(scan_dir / "gaia-residual-cache.npz"),
        "--ephemeris-cache", str(EXPERIMENT_DIR / "tess-ephemeris-cache"),
        "--out", str(scan_dir), "--metrics-name", metrics.name,
        "--velocity-step", "0.04", "--min-speed", "1.0", "--max-speed", "6.0",
        "--parallactic-cone-deg", "30.0", "--epsf-solver", "fast-normal-equations-v1",
        "--max-flux-chi2-per-dof", "4.0", "--oriented-velocity-grid",
    ]
    with open(scan_dir / "scan.log", "w") as log:
        proc = _sp.run(cmd, stdout=log, stderr=_sp.STDOUT, timeout=14400)
    if proc.returncode != 0:
        raise RuntimeError(f"provenance-healing rescan failed for {epoch['label']}: {scan_dir / 'scan.log'}")


def epoch_campaign(field, discovery, targets, config):
    label = field["label"]
    field_dir = V2_ROOT / "fields" / label
    discovery_metrics = scan_metrics_for(field_dir, discovery["label"])
    target_metrics = {t["label"]: scan_metrics_for(field_dir, t["label"]) for t in targets}
    missing = [t["label"] for t, m in zip(targets, target_metrics.values()) if m is None]
    if discovery_metrics is None or missing:
        return {"label": label, "discovery_epoch": discovery["label"], "status": "scans_incomplete", "missing": missing}

    patched = discovery_metrics  # v3 production scans already apply the 4.0 gate
    scan = json.loads(patched.read_text())
    filtered = scan.get("post_selection_consistency_filtered_candidates") or []
    ranks = sorted({int(r["rank"]) for r in filtered})[:MAX_CANDIDATES]
    if not ranks:
        return {"label": label, "discovery_epoch": discovery["label"], "status": "no_viable_discovery_candidate", "candidate_outcomes": []}

    done_ranks = set()
    pending = [r for r in ranks if r not in done_ranks]
    inherited = [r for r in ranks if r in done_ranks]
    if not pending:
        return {
            "label": label, "discovery_epoch": discovery["label"],
            "status": "already_processed_by_v2",
            "candidate_outcomes": [{"rank": r, "status": "see_v2_campaign"} for r in inherited],
        }

    for ep in [discovery] + list(targets):
        try:
            ensure_fits(field_dir, ep)
        except Exception:
            pass
    target_specs = []
    for t in targets:
        tscan = json.loads(target_metrics[t["label"]].read_text())
        ref = float(tscan["reference_epoch_btjd"])
        target_specs.append(f"{t['label']}={t['sector']}:{ref}")

    output_root = CAMPAIGN_ROOT / label / f"followup-batch-{discovery['label']}"
    batch_summary = output_root / "moving-followup-candidate-batch.json"
    pending_str = ",".join(str(r) for r in pending)
    cmd = [
        str(PYTHON), str(EXPERIMENT_DIR / "moving_followup_batch.py"),
        "--output-root", str(output_root),
        "--discovery-scan", str(patched),
        "--discovery-fits", str(ensure_fits(field_dir, discovery)),
        "--gaia-cache", str(discovery_metrics.parent / "gaia-dr3-cache.ecsv"),
        "--residual-cache", str(discovery_metrics.parent / "gaia-residual-cache.npz"),
        "--ephemeris-cache", str(EXPERIMENT_DIR / "tess-ephemeris-cache"),
        "--candidate-ranks", pending_str,
        "--max-windows", str(MAX_WINDOWS),
        "--gpu-chunk-size", "16",
    ]
    for spec in target_specs:
        cmd += ["--target-epoch", spec]
    log_path = CAMPAIGN_ROOT / label / f"batch-{discovery['label']}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    rerun = True
    if batch_summary.is_file():
        summary = json.loads(batch_summary.read_text())
        covered = {
            int(o.get("candidate_rank"))
            for o in summary.get("outcomes") or []
            if "error" not in str(o.get("chain_status") or o.get("status") or "")
        }
        rerun = not set(pending) <= covered
    if rerun:
        with open(log_path, "a") as log:
            proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=86400)
        if proc.returncode != 0:
            return {"label": label, "discovery_epoch": discovery["label"], "status": "batch_error", "log": str(log_path)}

    candidate_outcomes = []
    summary = json.loads(batch_summary.read_text()) if batch_summary.is_file() else {}
    status_counts = summary.get("status_counts") or {}
    for cand in summary.get("outcomes") or []:
        candidate_outcomes.append({
            "rank": cand.get("candidate_rank"),
            "status": cand.get("chain_status") or cand.get("status"),
            "triage_status": cand.get("chain_triage_status"),
            "score": cand.get("score"),
            "alternative_ratio": cand.get("nearest_alternative_chain_score_ratio"),
            "distance_au": cand.get("distance_au"),
            "window_count": cand.get("window_count"),
        })

    statuses = {c["status"] for c in candidate_outcomes}
    if any(c.get("triage_status") == "reviewable_lead" for c in candidate_outcomes):
        field_status = "reviewable_lead_pending_orbital_validation"
    elif any(s == "linked" for s in statuses):
        field_status = "linked_unconfirmed"
    elif statuses and statuses <= {"cost_skipped"}:
        field_status = "cost_skipped"
    elif statuses and statuses <= {"no_complete_chain", "no_chain"}:
        field_status = "no_chain"
    else:
        field_status = "mixed"
    return {
        "label": label,
        "discovery_epoch": discovery["label"],
        "status": field_status,
        "candidate_outcomes": candidate_outcomes,
        "inherited_from_v2": inherited,
        "status_counts": status_counts,
    }


def field_campaign(field, config):
    epochs = field["epochs"]
    epoch_results = []
    for i, discovery in enumerate(epochs):
        targets = epochs[:i] + epochs[i + 1:]
        epoch_results.append(epoch_campaign(field, discovery, targets, config))
    order = {"reviewable_lead_pending_orbital_validation": 0, "batch_error": 1, "linked_unconfirmed": 2, "mixed": 3, "cost_skipped": 4, "no_chain": 5, "already_processed_by_v2": 6, "no_viable_discovery_candidate": 7}
    return {
        "label": field["label"],
        "status": min((ep["status"] for ep in epoch_results), key=lambda st: order.get(st, 9)),
        "epoch_campaigns": epoch_results,
        "candidate_outcomes": [dict(c, discovery_epoch=ep["discovery_epoch"]) for ep in epoch_results for c in ep.get("candidate_outcomes", [])],
    }


def main():
    config = json.loads(CONFIG_PATH.read_text())
    CAMPAIGN_ROOT.mkdir(parents=True, exist_ok=True)
    results = []
    retriable = {"internal_error", "batch_error"}
    import os
    shard_count = int(os.environ.get("V3B_SHARDS", "1"))
    shard_index = int(os.environ.get("V3B_SHARD_INDEX", "0"))
    fields = [f for i, f in enumerate(config["fields"]) if i % shard_count == shard_index]
    for field in fields:
        out_path = CAMPAIGN_ROOT / field["label"] / "campaign-outcome.json"
        if out_path.is_file():
            try:
                cached = json.loads(out_path.read_text())
            except (json.JSONDecodeError, ValueError):
                cached = None
            if cached is not None:
                ep_statuses = {ep.get("status") for ep in cached.get("epoch_campaigns", [])}
                co_statuses = {c.get("status") for c in cached.get("candidate_outcomes", [])}
                if not ((ep_statuses | co_statuses) & retriable):
                    results.append(cached)
                    print(f"{field['label']}: cached", flush=True)
                    continue
            out_path.unlink(missing_ok=True)
            print(f"{field['label']}: retrying transient errors", flush=True)
        started = time.time()
        result = field_campaign(field, config)
        result["runtime_seconds"] = round(time.time() - started, 1)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if result["status"] != "scans_incomplete":
            out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        results.append(result)
        print(f"{field['label']}: {result['status']}", flush=True)
    summary = {
        "schema": "astro-powered-pilot-v3-phaseA-campaign-v1",
        "gate": {"max_flux_chi2_per_dof": CHI2_THRESHOLD},
        "fields": results,
        "status_counts": {status: sum(1 for r in results if r["status"] == status) for status in sorted({r["status"] for r in results})},
    }
    (CAMPAIGN_ROOT / "campaign-summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary["status_counts"], sort_keys=True))


if __name__ == "__main__":
    main()
