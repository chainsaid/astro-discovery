#!/usr/bin/env python3
"""Rebuild per-chip series-index.json for mosaic dirs from cutout metadata.
Mixed-night frames never enter one series: only the majority night is indexed."""
import json, sys, collections
from pathlib import Path
for base in sys.argv[1:]:
    base = Path(base)
    for cd in sorted(base.iterdir()):
        if not cd.is_dir():
            continue
        metas = []
        for mj in sorted(cd.glob("cutout-*.json")):
            try:
                metas.append(json.loads(mj.read_text()))
            except Exception:
                pass
        if not metas:
            continue
        nights = collections.Counter(str(m.get("date_obs", ""))[:10] for m in metas)
        top_night, _ = nights.most_common(1)[0]
        if len(nights) > 1:
            print(f"WARNING {cd}: mixed nights {dict(nights)}, indexing only {top_night}", flush=True)
        idx = [m for m in metas if str(m.get("date_obs", ""))[:10] == top_night]
        cur = cd / "series-index.json"
        old = len(json.loads(cur.read_text())) if cur.exists() else 0
        if len(idx) != old:
            cur.write_text(json.dumps(idx, indent=1, default=str))
            print(f"{cd.name}: index {old}->{len(idx)}")
