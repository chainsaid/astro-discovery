"""Production window campaign at the DES deep-field center (29.75, 0.55).

For each dense same-filter 7-day window: fetch full-CCD frames, scan with the
validated pipeline, triage against SkyBoT. Windows with <4 frames skipped.
Runs resumable: existing frames and finished scans are not repeated.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

ADAPTER = Path(__file__).resolve().parent
VENV_SCAN = "/home/ubuntu/repos/astro-discovery/.venv/bin/python"
VENV_FETCH = "/home/ubuntu/venvs/decatenv/bin/python"
RA, DEC = 29.75, 0.55


def enumerate_windows(min_frames=4):
    """Densest same-filter 7-day windows at the deep center, from the archive index."""
    from astroquery.noirlab import NOIRLab
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    from astropy.time import Time
    coord = SkyCoord(ra=RA * u.degree, dec=DEC * u.degree, frame="icrs")
    res = NOIRLab.query_region(coord, radius="0.001", hdu=True)
    rows = [r for r in res if "_ooi_" in str(r["archive_filename"]) and float(r["exposure"] or 0) >= 20
            and str(r["filter"])[0] in "griz"]
    recs = [(Time(str(r["file_dateobs"])[:19].replace(" ", "T"), format="isot").jd, str(r["filter"])[0]) for r in rows]
    cands = []
    for jd0, f0 in recs:
        n = sum(1 for jd, f in recs if f == f0 and jd0 <= jd < jd0 + 7)
        cands.append((n, jd0, f0))
    cands.sort(reverse=True)
    windows = []
    for n, jd0, f in cands:
        if n < min_frames:
            continue
        if any(abs(jd0 - w["jd"]) < 7 and f == w["filter"] for w in windows):
            continue
        windows.append({"jd": jd0, "filter": f, "count": n,
                        "start": Time(jd0, format="jd").isot[:10]})
    return windows


def fetch_window(win, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    from astropy.time import Time
    start = Time(win["jd"], format="jd").isot[:10]
    for day_offset in range(7):
        night = Time(win["jd"] + day_offset, format="jd").isot[:10]
        cmd = [VENV_FETCH, str(ADAPTER / "fetch_cutout_series.py"), str(RA), str(DEC),
               "--full-ccd", "--night", night, "--filter", win["filter"],
               "--epochs", "12", "--out", str(out)]
        for attempt in range(3):
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
            if r.returncode == 0:
                break
            time.sleep(30)


def scan_window(win, out):
    r = subprocess.run([VENV_SCAN, str(ADAPTER / "night_pipeline.py"), str(out)],
                       capture_output=True, text=True, timeout=7200)
    return r.stdout[-1500:]


def main():
    windows = enumerate_windows()
    print(f"{len(windows)} candidate windows", flush=True)
    results = []
    for win in windows[:8]:
        tag = f"hunt-win-{win['start'].replace('-','')}-{win['filter']}"
        out = Path.home() / tag
        print(f"window {win['start']} {win['filter']} ({win['count']} frames) -> {out}", flush=True)
        if not (out / "triage-results.json").exists():
            if len(list(out.glob("cutout-*.npz"))) < win["count"] - 1:
                fetch_window(win, out)
            scanlog = scan_window(win, out)
            print(scanlog[-800:], flush=True)
        triage = out / "triage-results.json"
        if triage.exists():
            rows = json.loads(triage.read_text())
            n_unknown = sum(1 for r in rows if r["verdict"] == "UNKNOWN")
            results.append({"window": win["start"], "filter": win["filter"],
                            "hits": len(rows), "unknown": n_unknown})
            print(f"  -> {len(rows)} hits, {n_unknown} UNKNOWN", flush=True)
    (Path.home() / "window-campaign-summary.json").write_text(json.dumps(results, indent=1))
    print("WINDOW CAMPAIGN DONE", flush=True)


if __name__ == "__main__":
    main()
