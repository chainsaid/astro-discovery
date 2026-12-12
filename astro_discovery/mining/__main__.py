"""Command-line interface for mining pilot planning and execution."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import load_config
from .planner import build_plan
from .runner import run_plan
from .tesscut import acquire_tess_cutout
from .triage import main as triage_main, triage_index_main


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m astro_discovery.mining")
    subparsers = parser.add_subparsers(dest="command", required=True)

    acquire = subparsers.add_parser("acquire", help="download one deterministic TESScut FITS cutout")
    acquire.add_argument("--ra", type=float, required=True)
    acquire.add_argument("--dec", type=float, required=True)
    acquire.add_argument("--size", type=int, required=True)
    acquire.add_argument("--sector", type=int, required=True)
    acquire.add_argument("--out", type=Path, required=True)

    plan = subparsers.add_parser("plan", help="print the dependency-ordered mining plan")
    plan.add_argument("config", type=Path)
    plan.add_argument("--python", default=sys.executable)

    triage = subparsers.add_parser("triage", help="build a compact candidate triage artifact")
    triage.add_argument("--chain-metrics", type=Path, required=True)
    triage.add_argument("--out", type=Path, required=True)
    triage.add_argument("--max-chains", type=int, default=10)
    triage.add_argument("--field-label", default="default")

    triage_index = subparsers.add_parser("triage-index", help="merge field triage artifacts into one candidate index")
    triage_index.add_argument("--artifact", action="append", required=True)
    triage_index.add_argument("--out", type=Path, required=True)

    run = subparsers.add_parser("run", help="execute or resume a mining pilot")
    run.add_argument("config", type=Path)
    run.add_argument("--python", default=sys.executable)
    run.add_argument("--force", action="store_true")
    run.add_argument("--only", action="append", default=None, help="run one named stage; repeatable")

    args = parser.parse_args(argv)
    if args.command == "acquire":
        out = acquire_tess_cutout(args.ra, args.dec, args.size, args.sector, args.out)
        print(json.dumps({"out": str(out), "bytes": out.stat().st_size}, separators=(",", ":")))
        return 0

    if args.command == "triage":
        return triage_main([
            "--chain-metrics", str(args.chain_metrics),
            "--out", str(args.out),
            "--max-chains", str(args.max_chains),
            "--field-label", args.field_label,
        ])

    if args.command == "triage-index":
        argv = ["--out", str(args.out)]
        for artifact in args.artifact:
            argv.extend(["--artifact", artifact])
        return triage_index_main(argv)

    config = load_config(args.config)
    pilot_plan = build_plan(config, python=args.python)
    if args.command == "plan":
        print(pilot_plan.dumps(), end="")
        return 0
    result = run_plan(pilot_plan, force=args.force, only=args.only)
    print(json.dumps({
        "status": result["status"],
        "manifest": result["manifest_path"],
        "failed_stage": result["failed_stage"],
        "stage_count": len(result["stages"]),
    }, separators=(",", ":")))
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
