"""Powered-pilot-v3 per-field injection preflight.

Round-2 depth map established that depth transfer is a per-field property that
row counts cannot predict, and that injection preflight is the standing
requirement before a field enters a powered campaign. This driver runs the
fast injection harness on one epoch per v3 field (the discovery-latest epoch)
once its production scan exists, and records pass/fail depth per field.

A field is depth-validated when flux-0.8 recovery is >= 8/9 (the round-2
criterion separating the 9/10 transferable fields from the field-002 collapse).
Fields failing preflight are not discarded: they still constrain brighter
populations, but their effective depth is recorded so the campaign power
accounting uses the measured depth rather than the assumed one.

Resumable: fields with a preflight artifact are skipped.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

EXPERIMENT_DIR = Path(__file__).parent
V3_ROOT = EXPERIMENT_DIR / "mining-runs/powered-pilot-v3"
CONFIG_PATH = EXPERIMENT_DIR / "mining-pilot-powered-v3.json"
PYTHON = Path("/home/ubuntu/repos/astro-discovery/.venv/bin/python")
PREFLIGHT_ROOT = V3_ROOT / "preflight"
DEPTH_PASS_RECOVERY = 8 / 9


def field_preflight(field):
    label = field["label"]
    field_dir = V3_ROOT / "fields" / label
    epoch = field["epochs"][-1]
    scan_dir = field_dir / "scans" / epoch["label"]
    fits = field_dir / "raw" / f"{epoch['label']}.fits"
    gz = field_dir / "raw" / f"{epoch['label']}.fits.gz"
    extracted = None
    result_path = PREFLIGHT_ROOT / label / "injection-preflight.json"
    if result_path.is_file():
        payload = json.loads(result_path.read_text())
        recovery = payload.get("flux_summary") or {}
        row = recovery.get("0.8") or {}
        rate08 = row.get("recovery_fraction")
        return {
            "label": label,
            "status": "depth_validated" if rate08 is not None and float(rate08) >= DEPTH_PASS_RECOVERY else "depth_degraded",
            "flux08_recovery": rate08,
            "epoch": epoch["label"],
            "artifact": str(result_path),
        }
    if not fits.is_file() and gz.is_file():
        import gzip as _gz, shutil as _sh, tempfile as _tf
        # decompress to a temporary copy: never recreate the raw file beside its gz,
        # or the duplicate permanently double-stores the epoch
        fd, tmpname = _tf.mkstemp(suffix=".fits", dir=str(field_dir / "raw"))
        import os as _os
        _os.close(fd)
        with _gz.open(gz, "rb") as src, open(tmpname, "wb") as dst:
            _sh.copyfileobj(src, dst)
        fits = Path(tmpname)
        extracted = fits
    metrics = scan_dir / f"matched-filter-scan-metrics-{epoch['label']}.json"
    if not fits.is_file() or not metrics.is_file():
        return {"label": label, "status": "scan_missing"}
    out_dir = PREFLIGHT_ROOT / label
    result_path = out_dir / "injection-preflight.json"
    if not result_path.is_file():
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(PYTHON), str(EXPERIMENT_DIR / "injection_recovery.py"), str(fits),
            "--gaia-cache", str(scan_dir / "gaia-dr3-cache.ecsv"),
            "--residual-cache", str(scan_dir / "gaia-residual-cache.npz"),
            "--out", str(out_dir),
            "--fluxes", "0.8",
        ]
        log_path = out_dir / "preflight.log"
        started = time.time()
        try:
            with open(log_path, "w") as log:
                proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=7200)
        finally:
            if extracted is not None:
                extracted.unlink(missing_ok=True)
        if proc.returncode != 0:
            return {"label": label, "status": "preflight_error", "log": str(log_path)}
        produced = sorted(out_dir.glob("injection-metrics*.json")) or sorted(out_dir.glob("*.json"))
        if not produced:
            return {"label": label, "status": "preflight_error", "log": str(log_path), "error": "no metrics artifact"}
        payload = json.loads(produced[0].read_text())
        payload["runtime_seconds"] = round(time.time() - started, 1)
        result_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    payload = json.loads(result_path.read_text())
    recovery = payload.get("flux_summary") or {}
    row = recovery.get("0.8") or {}
    rate08 = row.get("recovery_fraction")
    depth_validated = rate08 is not None and float(rate08) >= DEPTH_PASS_RECOVERY
    return {
        "label": label,
        "status": "depth_validated" if depth_validated else "depth_degraded",
        "flux08_recovery": rate08,
        "epoch": epoch["label"],
        "artifact": str(result_path),
    }


def main():
    config = json.loads(CONFIG_PATH.read_text())
    PREFLIGHT_ROOT.mkdir(parents=True, exist_ok=True)
    rows = []
    for field in config["fields"]:
        row = field_preflight(field)
        rows.append(row)
        print(f"{row['label']}: {row['status']}", flush=True)
    counts = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    summary = {
        "schema": "astro-powered-pilot-v3-preflight-v1",
        "depth_pass_criterion": f"flux-0.8 recovery >= {DEPTH_PASS_RECOVERY:.3f}",
        "fields": rows,
        "status_counts": counts,
    }
    (PREFLIGHT_ROOT / "preflight-summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
