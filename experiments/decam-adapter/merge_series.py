"""Merge multiple cutout-series directories into one, deduping by filename."""
import json, shutil, sys
from pathlib import Path

def merge(dirs, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    metas, seen = [], set()
    for d in dirs:
        d = Path(d)
        for p in sorted(d.glob("cutout-*.npz")):
            if p.name in seen:
                continue
            seen.add(p.name)
            shutil.copy2(p, out / p.name)
            j = p.with_suffix(".json")
            if j.exists():
                shutil.copy2(j, out / j.name)
                metas.append(json.loads(j.read_text()))
    metas.sort(key=lambda m: m["date_obs"])
    (out / "series-index.json").write_text(json.dumps(metas, indent=1, default=str))
    print(f"merged {len(metas)} epochs from {len(dirs)} dirs")

if __name__ == "__main__":
    *dirs, out = sys.argv[1:]
    merge(dirs, out)
