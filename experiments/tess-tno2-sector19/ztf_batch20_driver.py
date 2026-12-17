"""Item-20 batch driver: run ZTF confirmation scans over the 31 v3 candidates
that TESS-internal confirmation could not afford (cost_skipped/gpu_memory_exceeded).
Sequential, resumable: skips candidates whose artifact already exists."""
import json, subprocess, sys, time
from pathlib import Path

BASE = Path(__file__).parent
OUTDIR = BASE / "artifacts" / "ztf-batch20"
OUTDIR.mkdir(exist_ok=True)
targets_path = BASE / "artifacts" / "ztf-batch20-targets.json"
if not targets_path.exists():
    targets_path = BASE / "mining-runs/powered-pilot-v3/ztf-confirmation-targets.json"
targets = json.loads(targets_path.read_text())
only = sys.argv[1:] if len(sys.argv) > 1 else None
done, failed, skipped = 0, 0, 0
for t in targets:
    tag = f"{t['field']}-s{t['epoch']}-r{t['rank']}"
    if only and tag not in only:
        continue
    out = OUTDIR / f"ztf-confirm-{tag}.json"
    if out.exists():
        skipped += 1
        continue
    log = OUTDIR / f"ztf-confirm-{tag}.log"
    cmd = [str(BASE / ".." / ".." / ".venv" / "bin" / "python"), str(BASE / "ztf_confirmation_scan.py"),
           "--plan", str(BASE / t["plan"]), "--metrics", str(BASE / t["metrics"]),
           "--sector", str(t["epoch"]), "--field", t["field"], "--out", str(out)]
    print(f"[{time.strftime('%H:%M:%S')}] start {tag} status={t['status']}", flush=True)
    with open(log, "w") as lf:
        rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, timeout=3600).returncode
    if rc == 0 and out.exists():
        done += 1
        d = json.loads(out.read_text())
        b = d["best"]
        c = b["target"]["consistency"]
        print(f"  done {tag}: z{b['target']['z']:.1f} margin{b['margin']:.1f} med{c.get('median_flux_sigma')} cons={c['consistent']}", flush=True)
    else:
        failed += 1
        print(f"  FAILED {tag} rc={rc} (see {log.name})", flush=True)
print(f"batch complete: {done} done, {failed} failed, {skipped} pre-existing", flush=True)
