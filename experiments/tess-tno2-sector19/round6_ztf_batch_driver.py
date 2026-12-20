"""Round-6 batch driver: ZTF confirmation of round-5 single-epoch candidates.

Round-5 cross-epoch chaining was geometrically blind below 130 AU, but the
single-epoch detections are unaffected. This driver harvests every
consistency-filtered candidate from the campaign scan metrics, builds the
plan/tracklet-response inputs ztf_confirmation_scan.py expects (circular-
opposition distance fan, isotropic velocity covariance from scan grid
quantization), and runs the production confirmation scan per candidate.

Resumable: skips candidates whose outcome artifact exists. Shardable:
--shard N --shards M partitions the stable sorted target list.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from moving_followup_replan import circular_distance_and_grid  # noqa: E402

BASE = Path(__file__).parent
CAMPAIGN = BASE / "mining-runs" / "round5-campaign-100deg2"
OUTDIR = BASE / "artifacts" / "round6-ztf"
PLANDIR = OUTDIR / "plans"
OUTDIR.mkdir(exist_ok=True)
PLANDIR.mkdir(exist_ok=True)
PYTHON = str(BASE / ".." / ".." / ".venv" / "bin" / "python")

# scan velocity grid quantization is 0.04 px/day; detection velocity precision
# cannot be better than that. isotropic sigma 0.03 px/day is the honest
# round-5 fallback for round-4's refined tracklet-response covariance.
VELOCITY_SIGMA_PX_DAY = 0.03
COV = (np.eye(2) * VELOCITY_SIGMA_PX_DAY ** 2).tolist()


def harvest():
    targets = []
    for p in sorted(CAMPAIGN.glob("field-*-run/fields/*/scans/s*/matched-filter-scan-metrics-*.json")):
        metrics = json.loads(p.read_text())
        sector = int(str(p).split("/scans/s")[1].split("/")[0])
        field = str(p).split("/fields/")[1].split("/")[0]
        for c in metrics.get("post_selection_consistency_filtered_candidates") or []:
            targets.append({
                "field": field,
                "sector": sector,
                "rank": int(c["rank"]),
                "x": c["x"], "y": c["y"], "vx": c["vx"], "vy": c["vy"],
                "snr": c.get("calibrated_matched_filter_snr"),
                "metrics": str(p),
            })
    return targets


def build_inputs(t):
    tag = f"{t['field']}-s{t['sector']}-r{t['rank']}"
    cand_dir = PLANDIR / tag
    cand_dir.mkdir(exist_ok=True)
    plan_path = cand_dir / "moving-followup-response-plan.json"
    response_path = cand_dir / "tracklet-response.json"
    if plan_path.exists() and response_path.exists():
        return tag, cand_dir, None
    metrics = json.loads(Path(t["metrics"]).read_text())
    detection = {"rank": t["rank"], "x": t["x"], "y": t["y"], "vx": t["vx"], "vy": t["vy"]}
    try:
        circular, rho_grid = circular_distance_and_grid(detection, metrics, np.asarray(COV))
    except ValueError as exc:
        return tag, cand_dir, f"unplannable: {exc}"
    plan = {
        "schema": "round6-ztf-confirmation-plan",
        "generated_by": "round6_ztf_batch_driver.py",
        "detection": detection,
        "rho_grid_au": [float(v) for v in rho_grid],
        "circular_opposition_distance": circular,
        "limitations": [
            "round-5 detections lack refined tracklet-response covariance; "
            f"isotropic sigma {VELOCITY_SIGMA_PX_DAY} px/day assumed from scan grid quantization",
            "circular-opposition prior: sensitivity limited to near-circular near-opposition objects",
        ],
    }
    plan_path.write_text(json.dumps(plan, indent=1))
    response_path.write_text(json.dumps({
        "velocity_response": {"linearized_covariance_px_day2": COV},
        "provenance": "synthetic isotropic fallback, see plan limitations",
    }))
    return tag, cand_dir, None


def main():
    shard, shards = 0, 1
    if "--shard" in sys.argv:
        shard = int(sys.argv[sys.argv.index("--shard") + 1])
    if "--shards" in sys.argv:
        shards = int(sys.argv[sys.argv.index("--shards") + 1])
    targets = harvest()
    targets.sort(key=lambda t: f"{t['field']}-s{t['sector']}-r{t['rank']}")
    mine = [t for i, t in enumerate(targets) if i % shards == shard]
    print(f"shard {shard}/{shards}: {len(mine)} of {len(targets)} candidates", flush=True)
    done = failed = skipped = unplannable = 0
    for t in mine:
        tag = f"{t['field']}-s{t['sector']}-r{t['rank']}"
        out = OUTDIR / f"ztf-confirm-{tag}.json"
        if out.exists():
            skipped += 1
            continue
        tag, cand_dir, err = build_inputs(t)
        if err:
            (OUTDIR / f"ztf-confirm-{tag}.unplannable").write_text(err)
            unplannable += 1
            print(f"[{time.strftime('%H:%M:%S')}] {tag} {err}", flush=True)
            continue
        log = OUTDIR / f"ztf-confirm-{tag}.log"
        cmd = [PYTHON, str(BASE / "ztf_confirmation_scan.py"),
               "--plan", str(cand_dir / "moving-followup-response-plan.json"),
               "--metrics", t["metrics"],
               "--sector", str(t["sector"]), "--field", t["field"], "--out", str(out)]
        print(f"[{time.strftime('%H:%M:%S')}] start {tag}", flush=True)
        time.sleep(20)  # politeness throttle: IRSA rate-limit avoidance (round-4 batch may have triggered the egress block)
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
    print(f"shard {shard} complete: {done} done, {failed} failed, {unplannable} unplannable, {skipped} pre-existing", flush=True)


if __name__ == "__main__":
    main()
