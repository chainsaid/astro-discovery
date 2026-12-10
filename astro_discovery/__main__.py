"""Run the manual curation and discovery jobs."""
import argparse
import json
import sqlite3
from pathlib import Path

from . import CatalogError, curate, discover, load_catalogs, read_record, record_outcome, status_report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalogs", type=Path, default=Path("catalogs"))
    parser.add_argument("--db", type=Path, default=Path(".astro-discovery/state.sqlite3"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("validate", help="validate catalog records")
    ingest = commands.add_parser("curate", help="import a reviewed JSON record")
    ingest.add_argument("record", type=Path)
    commands.add_parser("discover", help="evaluate affected catalog combinations")
    commands.add_parser("status", help="list active research briefs and recorded outcomes")
    report = commands.add_parser("record-outcome", help="attach a human-reviewed result")
    report.add_argument("key")
    report.add_argument("run_id")
    report.add_argument("status", choices=("inconclusive", "candidate", "rejected", "supported"))
    report.add_argument("note")
    args = parser.parse_args(argv)
    try:
        if args.command == "validate":
            output = {"valid_records": len(load_catalogs(args.catalogs))}
        elif args.command == "curate":
            r = read_record(args.record)
            output = {"inserted": curate(args.catalogs, r), "id": r["id"], "version": r["version"]}
        elif args.command == "discover":
            output = discover(args.catalogs, args.db)
        elif args.command == "status":
            output = status_report(args.db)
        else:
            output = {"inserted": record_outcome(args.db, args.key, args.run_id, args.status, args.note)}
    except (CatalogError, OSError, sqlite3.Error) as exc:
        parser.exit(2, f"astro-discovery: {exc}\n")
    print(json.dumps(output, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
