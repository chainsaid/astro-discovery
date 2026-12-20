"""Round-6 pair-tolerant chain re-mining pilot.

The production chain stage required one candidate per epoch (Cartesian product
across ALL epochs); movers that leave the small cutout over cross-year baselines
could never chain. This pilot re-links the surviving scan-metric candidates over
epoch PAIRS and physical-fits them: injection-validated separation is chi2 ~1
(real) vs >=250 (noise), so any pair-chain with chi2 < 10 is a real-mover lead.

Scope default: fields with candidates in >=2 epochs. Streams raw cutouts for WCS
only (re-downloaded then deleted). Resumable per field.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from round6_noise_chain_control import epoch_row, link_rows  # noqa: E402

BASE = Path(__file__).parent
CAMPAIGN = BASE / "mining-runs" / "round5-campaign-100deg2"
VENV = str(BASE / ".." / ".." / ".venv" / "bin" / "python")
OUTDIR = BASE / "artifacts" / "round6-pair-remine"
OUTDIR.mkdir(exist_ok=True)


def harvest():
    fields = {}
    for p in sorted(CAMPAIGN.glob("field-*-run/fields/*/scans/s*/matched-filter-scan-metrics-*.json")):
        d = json.loads(p.read_text())
        sector = int(str(p).split("/scans/s")[1].split("/")[0])
        field = str(p).split("/fields/")[1].split("/")[0]
        n = len(d.get("post_selection_consistency_filtered_candidates") or [])
        fields.setdefault(field, {})[sector] = n
    return {f: v for f, v in fields.items() if sum(1 for x in v.values() if x > 0) >= 2}


def main():
    shard = int(sys.argv[sys.argv.index("--shard") + 1]) if "--shard" in sys.argv else 0
    shards = int(sys.argv[sys.argv.index("--shards") + 1]) if "--shards" in sys.argv else 1
    targets = sorted(harvest().items())
    mine = [kv for i, kv in enumerate(targets) if i % shards == shard]
    print(f"shard {shard}/{shards}: {len(mine)} of {len(targets)} pair-linkable fields", flush=True)
    import os
    env = dict(os.environ, PYTHONPATH="/home/ubuntu/repos/astro-discovery")
    for field, sec_counts in mine:
        out = OUTDIR / f"{field}.json"
        if out.exists():
            print(field, "cached", flush=True)
            continue
        sectors = sorted(sec_counts)
        rawdir = CAMPAIGN / f"{field}-run" / "fields" / field / "raw"
        cfg = CAMPAIGN / f".field-config-{field}.json"
        missing = [s for s in sectors if not (rawdir / f"s{s}.fits").exists()]
        if missing:
            only = " ".join(f"--only acquire:s{s}" for s in missing)
            cmd = f"cd {BASE} && {VENV} -m astro_discovery.mining run {cfg} {only} --force"
            rc = subprocess.run(cmd, shell=True, capture_output=True, timeout=2400, env=env).returncode
            if rc != 0:
                print(field, "download failed", flush=True)
                continue
        rows = {}
        try:
            rows = {s: epoch_row(field, s) for s in sectors}
        except Exception as exc:
            print(field, "epoch rows failed:", exc, flush=True)
            continue
        result = {"field": field, "sector_candidate_counts": sec_counts, "pairs": {}}
        pair_failures = 0
        pairs = [(a, b) for i, a in enumerate(sectors) for b in sectors[i + 1:]]
        for a, b in pairs:
            pair = [rows[a], rows[b]]
            if 0 in [len(r["production_candidates"]) for r in pair]:
                continue
            try:
                linked = link_rows(pair)
            except Exception as exc:
                pair_failures += 1
                print(field, f"s{a}_s{b}", "link failed:", type(exc).__name__, flush=True)
                continue
            chains = [{
                "chi2": float(c["chi2"]),
                "distance_au": c.get("distance_au"),
                "physical_distance": bool(c.get("physical_distance")),
                "epoch_positions": {k: {"x": round(v["x"], 2), "y": round(v["y"], 2), "z": round(float(v.get("z") or 0), 2)} for k, v in c["epoch_positions"].items()},
                "heliocentric_rate_xi_deg_day": c.get("heliocentric_rate_xi_deg_day"),
                "heliocentric_rate_eta_deg_day": c.get("heliocentric_rate_eta_deg_day"),
            } for c in linked]
            chains.sort(key=lambda c: c["chi2"])
            entry = {
                "chains": len(chains),
                "best_chi2": chains[0]["chi2"] if chains else None,
                "chi2_lt_10": sum(1 for c in chains if c["chi2"] < 10),
                "top_chains": chains[:5],
                "consecutive": bool(b - a == 1),
            }
            result["pairs"][f"s{a}_s{b}"] = entry
            if chains and chains[0]["chi2"] < 10:
                print(f"!!! {field} s{a}_s{b}: HIT chi2={chains[0]['chi2']:.2f}", flush=True)
        if pair_failures:
            # incomplete: do not cache, so a later run retries the failed pairs
            print(field, f"INCOMPLETE ({pair_failures} pair failures), not cached", flush=True)
        else:
            out.write_text(json.dumps(result, indent=1))
        print(field, "done", {k: v.get("best_chi2") for k, v in result["pairs"].items()}, flush=True)
        for s in sectors:
            f = rawdir / f"s{s}.fits"
            if f.exists():
                f.unlink()
    print(f"shard {shard} REMINE COMPLETE", flush=True)


if __name__ == "__main__":
    main()
