"""Coverage-driven dense-night campaign for the deep field region.

Census the archive for nights with enough optical exposures covering the
deep-field region, then fetch each night's frames (full CCD) and scan with
night_pipeline when ready. Unlike window_campaign, this targets DENSE single
nights — the scan statistics regime the machine is validated for — and uses
region coverage (radius 0.35 deg) rather than exact-point coverage, because
full-CCD extraction makes every frame useful across its whole footprint.

Usage: python dense_campaign.py  (resumable, safe to restart)
"""
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

RA, DEC = 29.75, 0.55
MIN_EXPOSURES = 4
BANDS = "gri"
STATE = Path.home() / "dense-campaign-state.json"


def census():
    from astroquery.noirlab import NOIRLab
    from astropy.coordinates import SkyCoord
    res = NOIRLab.query_region(SkyCoord(RA, DEC, unit="deg"), radius="0.35", hdu=True)
    nights = defaultdict(set)
    for r in res:
        if "_ooi_" not in str(r["archive_filename"]):
            continue
        try:
            exp = float(r["exposure"] or 0)
        except Exception:
            exp = 0
        if exp < 20:
            continue
        night = str(r["file_dateobs"])[:10]
        filt = str(r["filter"])[0]
        if filt in BANDS:
            # Dedupe by exposure timestamp: reprocessed versions of one
            # exposure share its dateobs but get distinct archive filenames.
            nights[(night, filt)].add(str(r["file_dateobs"])[:19])
    ranked = sorted(((k[0], k[1], len(v)) for k, v in nights.items()), key=lambda t: -t[2])
    return [(n, f, c) for n, f, c in ranked if c >= MIN_EXPOSURES]


def main():
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    nights = census()
    print(f"{len(nights)} dense nights (>= {MIN_EXPOSURES} exposures):")
    for n, f, c in nights:
        print(f"  {n} {f}: {c}")
    for night, filt, count in nights:
        key = f"{night}-{filt}"
        edir = Path.home() / f"densex-{key}"
        edir.mkdir(exist_ok=True)
        mjds = set()
        for meta in edir.glob("cutout-*.json"):
            try:
                m = json.loads(meta.read_text())
                if not bool(m.get("full_ccd")):
                    continue
                mjds.add(str(m.get("date_obs", ""))[:19])
            except Exception:
                pass
        have = len(mjds)
        scanned = (edir / "scan-results.npz").exists()
        print(f"{key}: have {have}/{count} scanned={scanned}", flush=True)
        if scanned:
            state[key] = "scanned"
            continue
        if have < min(count, 10):
            print(f"fetching {key}...", flush=True)
            cmd = [
                sys.executable,
                "fetch_cutout_series.py", str(RA), str(DEC),
                "--night", night, "--filter", filt, "--epochs", "20",
                "--min-exptime", "20",
                "--full-ccd", "--size", "512", "--out", str(edir),
            ]
            r = subprocess.run(cmd, capture_output=True, text=True, cwd=Path(__file__).parent)
            print(f"fetch {key} rc={r.returncode} tail: {r.stdout[-120:]!r}", flush=True)
        # scanning is handled by the GPU-aware driver; just record state
        state[key] = "fetched" if have >= 4 else "partial"
    STATE.write_text(json.dumps(state, indent=1))
    print("campaign pass complete", flush=True)


if __name__ == "__main__":
    main()
