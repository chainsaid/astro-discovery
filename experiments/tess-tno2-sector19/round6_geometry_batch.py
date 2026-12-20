"""Round-6 filler: chain-geometry acceptance across the 8 sample fields.

Re-downloads missing raw fits per field (streaming: deletes them again after
the noiseless analysis since only metrics matter downstream), then runs
chain_geometry_analysis. Results persist under artifacts/round6-geometry/.
"""
import json
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).parent
VENV = str(BASE / ".." / ".." / ".venv" / "bin" / "python")
OUTDIR = BASE / "artifacts" / "round6-geometry"
OUTDIR.mkdir(exist_ok=True)
FIELDS = ["field-001", "field-050", "field-128", "field-150", "field-230", "field-299", "field-322", "field-319"]
CAMPAIGN = BASE / "mining-runs" / "round5-campaign-100deg2"
ENV = {"PYTHONPATH": "/home/ubuntu/repos/astro-discovery"}
import os
env = dict(os.environ, **ENV)

for field in FIELDS:
    out = OUTDIR / f"geom-{field}.json"
    if out.exists():
        print(field, "cached", flush=True)
        continue
    cfg = CAMPAIGN / f".field-config-{field}.json"
    if not cfg.exists():
        print(field, "MISSING CONFIG", flush=True)
        continue
    conf = json.loads(cfg.read_text())
    epochs = [(e["label"] if isinstance(e, dict) else e) for e in conf["fields"][0]["epochs"]]
    rawdir = CAMPAIGN / f"{field}-run" / "fields" / field / "raw"
    missing = [e for e in epochs if not (rawdir / f"{e}.fits").exists()]
    if missing:
        only = " ".join(f"--only acquire:{e}" for e in missing)
        cmd = f"cd {BASE} && {VENV} -m astro_discovery.mining run {cfg} {only} --force"
        rc = subprocess.run(cmd, shell=True, capture_output=True, timeout=2400, env=env).returncode
        print(field, "download rc", rc, flush=True)
        if rc != 0:
            continue
    cmd = f"cd {BASE} && {VENV} chain_geometry_analysis.py {cfg} {field} 2000"
    r = subprocess.run(cmd, shell=True, capture_output=True, timeout=3600, env=env)
    txt = r.stdout.decode()
    if "{" in txt:
        try:
            d = json.loads(txt[txt.index("{"):])
            out.write_text(json.dumps(d, indent=1))
            print(field, "done", {k: round(v["accept_fraction_any_pair"], 3) for k, v in d["any_pair_acceptance"].items()}, flush=True)
        except Exception as exc:
            print(field, "parse fail", exc, flush=True)
    else:
        print(field, "no result:", r.stderr.decode()[-300:], flush=True)
    # streaming cleanup: raw fits are re-downloadable; keep disk bounded
    if field != "field-001":
        for e in epochs:
            f = rawdir / f"{e}.fits"
            if f.exists():
                f.unlink()
print("BATCH DONE", flush=True)
