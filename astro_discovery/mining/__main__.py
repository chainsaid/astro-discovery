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

    select_fields = subparsers.add_parser("select-fields", help="generate a batch mining pilot config from TESS sector coverage")
    select_fields.add_argument("selection", type=Path)
    select_fields.add_argument("--out", type=Path, required=True)
    select_fields.add_argument("--metrics-out", type=Path, required=True)

    plan = subparsers.add_parser("plan", help="print the dependency-ordered mining plan")
    plan.add_argument("config", type=Path)
    plan.add_argument("--python", default=sys.executable)

    triage = subparsers.add_parser("triage", help="build a compact candidate triage artifact")
    triage.add_argument("--chain-metrics", type=Path, required=True)
    triage.add_argument("--out", type=Path, required=True)
    triage.add_argument("--max-chains", type=int, default=10)
    triage.add_argument("--field-label", default="default")

    screen = subparsers.add_parser("screen", help="screen one candidate triage artifact")
    screen.add_argument("--triage", type=Path, required=True)
    screen.add_argument("--scan-metrics", nargs=2, action="append", required=True, metavar=("LABEL", "PATH"))
    screen.add_argument("--out", type=Path, required=True)
    screen.add_argument("--known-object-radius-arcsec", type=float, default=30.0)
    screen.add_argument("--known-object-min-epoch-matches", type=int, default=2)
    screen.add_argument("--skybot-cache-dir", type=Path, default=None)
    screen.add_argument("--skybot-timeout-seconds", type=float, default=20.0)
    screen.add_argument("--observer", default="C57")
    screen.add_argument("--artifact-max-stationary-fraction", type=float, default=0.6)
    screen.add_argument("--artifact-max-reversed-fraction", type=float, default=0.6)
    screen.add_argument("--artifact-min-random-path-score", type=float, default=3.0)
    screen.add_argument("--artifact-min-same-path-local-score", type=float, default=3.0)

    triage_index = subparsers.add_parser("triage-index", help="merge field triage artifacts into one candidate index")
    triage_index.add_argument("--artifact", action="append", required=True)
    triage_index.add_argument("--out", type=Path, required=True)

    archive_ztf = subparsers.add_parser("archive-ztf", help="validate one screened chain in ZTF archive images")
    archive_ztf.add_argument("--screened-triage", type=Path, required=True)
    archive_ztf.add_argument("--chain-metrics", type=Path, required=True)
    archive_ztf.add_argument("--physical-chain-rank", type=int, default=1)
    archive_ztf.add_argument("--window-epoch-label", required=True)
    archive_ztf.add_argument("--epoch", nargs=3, action="append", required=True, metavar=("LABEL", "FITS", "SCAN_METRICS"))
    archive_ztf.add_argument("--ztf-script", type=Path, required=True)
    archive_ztf.add_argument("--out", type=Path, required=True)
    archive_ztf.add_argument("--summary-out", type=Path, required=True)
    archive_ztf.add_argument("--cache", type=Path, required=True)
    archive_ztf.add_argument("--metadata-cache", type=Path, required=True)
    archive_ztf.add_argument("--window-pad-days", type=float, default=2.0)
    archive_ztf.add_argument("--filtercode", default="zr")
    archive_ztf.add_argument("--max-exposures-per-group", type=int, default=20)
    archive_ztf.add_argument("--min-exposures-per-group", type=int, default=3)
    archive_ztf.add_argument("--group-days", type=float, default=14.0)
    archive_ztf.add_argument("--metadata-size-deg", type=float, default=2.2)
    archive_ztf.add_argument("--size-arcsec", type=int, default=240)
    archive_ztf.add_argument("--max-seeing", type=float, default=2.5)
    archive_ztf.add_argument("--min-maglimit", type=float, default=20.0)

    archive_index = subparsers.add_parser("archive-index", help="merge archive validation artifacts")
    archive_index.add_argument("--artifact", action="append", required=True)
    archive_index.add_argument("--out", type=Path, required=True)

    run = subparsers.add_parser("run", help="execute or resume a mining pilot")
    run.add_argument("config", type=Path)
    run.add_argument("--python", default=sys.executable)
    run.add_argument("--force", action="store_true")
    run.add_argument("--continue-on-failure", action="store_true")
    run.add_argument("--only", action="append", default=None, help="run one named stage; repeatable")

    args = parser.parse_args(argv)
    if args.command == "acquire":
        out = acquire_tess_cutout(args.ra, args.dec, args.size, args.sector, args.out)
        print(json.dumps({"out": str(out), "bytes": out.stat().st_size}, separators=(",", ":")))
        return 0

    if args.command == "select-fields":
        from .field_selection import generate_pilot

        result = generate_pilot(args.selection, args.out, args.metrics_out)
        print(json.dumps({
            "out": None if result["pilot_config"] is None else str(args.out),
            "metrics_out": str(args.metrics_out),
            "selected_field_count": result["selection_result"]["selected_field_count"],
            "selected_epoch_count": result["selection_result"]["selected_epoch_count"],
        }, separators=(",", ":")))
        return 0

    if args.command == "triage":
        return triage_main([
            "--chain-metrics", str(args.chain_metrics),
            "--out", str(args.out),
            "--max-chains", str(args.max_chains),
            "--field-label", args.field_label,
        ])

    if args.command == "screen":
        from .screening import main as screening_main

        argv = [
            "--triage", str(args.triage),
            "--out", str(args.out),
            "--known-object-radius-arcsec", str(args.known_object_radius_arcsec),
            "--known-object-min-epoch-matches", str(args.known_object_min_epoch_matches),
            "--skybot-timeout-seconds", str(args.skybot_timeout_seconds),
            "--observer", args.observer,
            "--artifact-max-stationary-fraction", str(args.artifact_max_stationary_fraction),
            "--artifact-max-reversed-fraction", str(args.artifact_max_reversed_fraction),
            "--artifact-min-random-path-score", str(args.artifact_min_random_path_score),
            "--artifact-min-same-path-local-score", str(args.artifact_min_same_path_local_score),
        ]
        if args.skybot_cache_dir is not None:
            argv.extend(["--skybot-cache-dir", str(args.skybot_cache_dir)])
        for label, path in args.scan_metrics:
            argv.extend(["--scan-metrics", label, path])
        return screening_main(argv)

    if args.command == "archive-ztf":
        from .archive import ztf_archive_main

        argv = [
            "--screened-triage", str(args.screened_triage),
            "--chain-metrics", str(args.chain_metrics),
            "--physical-chain-rank", str(args.physical_chain_rank),
            "--window-epoch-label", args.window_epoch_label,
            "--ztf-script", str(args.ztf_script),
            "--out", str(args.out),
            "--summary-out", str(args.summary_out),
            "--cache", str(args.cache),
            "--metadata-cache", str(args.metadata_cache),
            "--window-pad-days", str(args.window_pad_days),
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
            argv.extend(["--epoch", label, fits_path, metrics_path])
        return ztf_archive_main(argv)

    if args.command == "archive-index":
        from .archive import archive_index_main

        argv = ["--out", str(args.out)]
        for artifact in args.artifact:
            argv.extend(["--artifact", artifact])
        return archive_index_main(argv)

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
    result = run_plan(pilot_plan, force=args.force, only=args.only, continue_on_failure=args.continue_on_failure)
    print(json.dumps({
        "status": result["status"],
        "manifest": result["manifest_path"],
        "failed_stage": result["failed_stage"],
        "stage_count": len(result["stages"]),
    }, separators=(",", ":")))
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
