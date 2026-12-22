"""Multi-night campaign driver: for each target (position, night/window spec),
fetch full-CCD frames, run night_pipeline, collect triage results."""
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

ADAPTER = Path(__file__).resolve().parent
VENV_SCAN = "/home/ubuntu/repos/astro-discovery/.venv/bin/python"
VENV_FETCH = "/home/ubuntu/venvs/decatenv/bin/python"


def run_night(ra, dec, night, filter_letter, out, size=None, epochs=20):
    """Fetch + scan one dense night at one position. Returns triage path."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    n_existing = len(list(out.glob("cutout-*.npz")))
    if n_existing < 6:
        cmd = [VENV_FETCH, str(ADAPTER / "fetch_cutout_series.py"), str(ra), str(dec),
               "--full-ccd", "--night", night, "--filter", filter_letter,
               "--epochs", str(epochs), "--out", str(out)]
        print(f"fetching {night} {filter_letter} at ({ra},{dec})", flush=True)
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
        print(r.stdout[-300:], flush=True)
    # pipeline
    print("running pipeline", flush=True)
    r = subprocess.run([VENV_SCAN, str(ADAPTER / "night_pipeline.py"), str(out)],
                       capture_output=True, text=True, timeout=7200)
    print(r.stdout[-1200:], flush=True)
    print(r.stderr[-300:], flush=True)
    return out / "triage-results.json"


CAMPAIGN = [
    # r-band scan week window nights at (30.5,-0.3): dense r coverage early Nov 2012
    dict(ra=30.5, dec=-0.3, night="2012-11-02", filter_letter="r", out=Path.home() / "hunt-20121102-r"),
    dict(ra=30.5, dec=-0.3, night="2012-11-03", filter_letter="r", out=Path.home() / "hunt-20121103-r"),
    dict(ra=30.5, dec=-0.3, night="2012-11-04", filter_letter="r", out=Path.home() / "hunt-20121104-r"),
]


if __name__ == "__main__":
    summary = []
    for target in CAMPAIGN:
        try:
            path = run_night(**target)
            if path.exists():
                rows = json.loads(path.read_text())
                n_known = sum(1 for r in rows if r["verdict"] == "KNOWN")
                n_unknown = sum(1 for r in rows if r["verdict"] == "UNKNOWN")
                summary.append({"target": target["night"], "known": n_known, "unknown": n_unknown,
                                "hits": len(rows)})
                print(f"{target['night']}: {len(rows)} hits, {n_known} known, {n_unknown} unknown", flush=True)
            else:
                summary.append({"target": target["night"], "error": "no triage output"})
        except Exception as exc:
            print(f"{target['night']}: failed {type(exc).__name__} {str(exc)[:120]}", flush=True)
            summary.append({"target": target["night"], "error": str(exc)[:200]})
    (Path.home() / "campaign-summary.json").write_text(json.dumps(summary, indent=1))
    print("CAMPAIGN DONE", flush=True)
