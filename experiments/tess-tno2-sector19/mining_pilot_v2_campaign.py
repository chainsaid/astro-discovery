"""Batch mining pilot v2 campaign driver: mosaic/moving-followup outcomes per field.

For every v2 field, the latest-epoch production scan is the discovery scan.
Consistency-filtered candidates (ranks 1-3) enter the mosaic moving-followup
batch machinery, which acquires and scans followup windows at the field's two
other epochs and links chains. Every candidate receives an explicit outcome;
fields aggregate to linked / no-chain / no-candidates / cost-skipped outcomes.
Chains reaching reviewable_lead triage additionally receive oracle-controlled
orbital consistency validation before the lead is recorded.

Resumable: fields with a completed campaign artifact are skipped.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

EXPERIMENT_DIR = Path(__file__).parent
V2_ROOT = EXPERIMENT_DIR / "mining-runs/ecliptic-multiepoch-pilot-v2"
CONFIG_PATH = EXPERIMENT_DIR / "mining-pilot-ecliptic-multiepoch-v2.json"
CAMPAIGN_ROOT = V2_ROOT / "campaign"
PYTHON = EXPERIMENT_DIR.parent.parent / ".venv/bin/python"
MAX_CANDIDATES = 3
MAX_WINDOWS = 24


def scan_metrics_for(field_dir, label):
    path = field_dir / "scans" / label / f"matched-filter-scan-metrics-{label}.json"
    return path if path.is_file() else None


def epoch_campaign(field, discovery, targets, config):
    label = field["label"]
    field_dir = V2_ROOT / "fields" / label
    discovery_metrics = scan_metrics_for(field_dir, discovery["label"])
    target_metrics = {t["label"]: scan_metrics_for(field_dir, t["label"]) for t in targets}
    missing = [t["label"] for t, m in zip(targets, target_metrics.values()) if m is None]
    if discovery_metrics is None or missing:
        return {"label": label, "discovery_epoch": discovery["label"], "status": "scans_incomplete", "missing": missing + ([] if discovery_metrics else [discovery["label"]])}

    scan = json.loads(discovery_metrics.read_text())
    filtered = scan.get("post_selection_consistency_filtered_candidates") or []
    ranks = sorted({int(r["rank"]) for r in filtered})[:MAX_CANDIDATES]
    if not ranks:
        return {"label": label, "discovery_epoch": discovery["label"], "status": "no_viable_discovery_candidate", "candidate_outcomes": []}

    target_specs = []
    for t in targets:
        tscan = json.loads(target_metrics[t["label"]].read_text())
        ref = float(tscan["reference_epoch_btjd"])
        target_specs.append(f"{t['label']}={t['sector']}:{ref}")

    output_root = CAMPAIGN_ROOT / label / f"followup-batch-{discovery['label']}"
    batch_summary = output_root / "moving-followup-candidate-batch.json"
    if not batch_summary.is_file():
        cmd = [
            str(PYTHON), str(EXPERIMENT_DIR / "moving_followup_batch.py"),
            "--output-root", str(output_root),
            "--discovery-scan", str(discovery_metrics),
            "--discovery-fits", str(field_dir / "raw" / f"{discovery['label']}.fits"),
            "--gaia-cache", str(discovery_metrics.parent / "gaia-dr3-cache.ecsv"),
            "--residual-cache", str(discovery_metrics.parent / "gaia-residual-cache.npz"),
            "--ephemeris-cache", str(EXPERIMENT_DIR / "tess-ephemeris-cache"),
            "--max-candidates", str(MAX_CANDIDATES),
            "--max-windows", str(MAX_WINDOWS),
            "--gpu-chunk-size", "16",
        ]
        for spec in target_specs:
            cmd += ["--target-epoch", spec]
        log_path = CAMPAIGN_ROOT / label / f"batch-{discovery['label']}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "w") as log:
            proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=86400)
        if proc.returncode != 0:
            return {"label": label, "discovery_epoch": discovery["label"], "status": "batch_error", "log": str(log_path)}

    candidate_outcomes = []
    status_counts = {}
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
    if not candidate_outcomes:
        for rank in ranks:
            cand_root = output_root / f"candidate-rank-{rank}"
            validations = sorted(cand_root.glob("moving-followup-*.json"))
            status = "unknown"
            triage = None
            score = None
            for vp in validations:
                payload = json.loads(vp.read_text())
                if "chain_outcome" in payload:
                    status = (payload["chain_outcome"] or {}).get("status", status)
                    triage = (payload.get("chain_quality") or {}).get("triage_status")
                    score = (payload.get("selected_chain") or {}).get("score")
            candidate_outcomes.append({"rank": rank, "status": status, "triage_status": triage, "score": score})

    statuses = {c["status"] for c in candidate_outcomes}
    if any(c.get("triage_status") == "reviewable_lead" for c in candidate_outcomes):
        # the calibration program showed mosaic-path scan-level gates alone pass
        # noise coincidences, so a reviewable triage is never a lead until the
        # oracle-controlled orbital consistency validation confirms it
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
        "status_counts": status_counts,
    }


def field_campaign(field, config):
    """Run every epoch as a discovery scan: a mover is in the fixed window at
    whichever epoch it passes through, so restricting to the latest epoch
    misses movers present at earlier epochs."""
    epochs = field["epochs"]
    epoch_results = []
    for i, discovery in enumerate(epochs):
        targets = epochs[:i] + epochs[i + 1:]
        ep = epoch_campaign(field, discovery, targets, config)
        epoch_results.append(ep)
    order = {"reviewable_lead_pending_orbital_validation": 0, "batch_error": 1, "linked_unconfirmed": 2, "mixed": 3, "cost_skipped": 4, "no_chain": 5, "no_viable_discovery_candidate": 6}
    merged = {
        "label": field["label"],
        "status": min((ep["status"] for ep in epoch_results), key=lambda st: order.get(st, 9)),
        "epoch_campaigns": epoch_results,
        "candidate_outcomes": [dict(c, discovery_epoch=ep["discovery_epoch"]) for ep in epoch_results for c in ep.get("candidate_outcomes", [])],
    }
    return merged


def main():
    config = json.loads(CONFIG_PATH.read_text())
    CAMPAIGN_ROOT.mkdir(parents=True, exist_ok=True)
    results = []
    for field in config["fields"]:
        out_path = CAMPAIGN_ROOT / field["label"] / "campaign-outcome.json"
        if out_path.is_file():
            results.append(json.loads(out_path.read_text()))
            print(f"{field['label']}: cached", flush=True)
            continue
        started = time.time()
        result = field_campaign(field, config)
        result["runtime_seconds"] = round(time.time() - started, 1)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if result["status"] != "scans_incomplete":
            # transient incompleteness must not be cached: once scans finish the
            # field has to reprocess, otherwise followup would never run
            out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        results.append(result)
        print(f"{field['label']}: {result['status']}", flush=True)
    summary = {
        "schema": "astro-mining-pilot-v2-campaign-v1",
        "fields": results,
        "status_counts": {status: sum(1 for r in results if r["status"] == status) for status in sorted({r["status"] for r in results})},
    }
    (CAMPAIGN_ROOT / "campaign-summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary["status_counts"], sort_keys=True))


if __name__ == "__main__":
    main()
