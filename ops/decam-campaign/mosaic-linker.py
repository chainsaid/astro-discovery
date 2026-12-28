#!/usr/bin/env python3
"""Cross-night linking per mosaic chip column.

For each chip present (scanned) in 2+ mosaic nights, run link_dense_nights
over that chip's per-night series dirs. Writes link results per chip.
"""
import sys, json
from pathlib import Path
sys.path.insert(0, "/home/ubuntu/repos/astro-discovery/experiments/decam-adapter")
import os
os.chdir("/home/ubuntu/repos/astro-discovery/experiments/decam-adapter")
import link_dense_nights as L

def main(nightdirs):
    # map chip -> list of series dirs with scan products
    chips = {}
    for nd in nightdirs:
        nd = Path(nd)
        for chipdir in sorted(nd.iterdir()):
            if not chipdir.is_dir():
                continue
            if (chipdir / "scan-hits.json").exists():
                chips.setdefault(chipdir.name, []).append(chipdir)
    outdir = Path("/home/ubuntu/mosaic-links")
    outdir.mkdir(exist_ok=True)
    for chip, dirs in sorted(chips.items()):
        if len(dirs) < 2:
            continue
        out = outdir / f"link-{chip}.json"
        nights_covered = [d.parent.name for d in dirs]
        if out.exists():
            try:
                prev = json.loads(out.read_text())
                if prev.get("nights") == nights_covered:
                    continue  # already linked this exact set
            except Exception:
                pass
        print(f"linking {chip}: {len(dirs)} nights", flush=True)
        try:
            L.main(dirs, out)
            # annotate with nights for incremental re-linking
            data = json.loads(out.read_text())
            data["nights"] = nights_covered
            out.write_text(json.dumps(data, indent=1, default=str))
        except Exception as exc:
            print(f"link {chip} failed: {exc}", flush=True)

if __name__ == "__main__":
    main(sys.argv[1:] or sorted(str(p) for p in Path("/home/ubuntu").glob("hunt-mc1-*-g")))
