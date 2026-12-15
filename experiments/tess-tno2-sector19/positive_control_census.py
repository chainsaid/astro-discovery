"""Census of known objects inside the v2 pilot footprints (positive control selection).

SkyBoT cone search per field-epoch at the scan reference epoch. The scan
candidate lists already exist, so any sufficiently bright known object in
footprint is a free positive control.
"""
import json
import urllib.parse
import urllib.request
from pathlib import Path

from astropy.io.votable import parse as vot_parse

OUT = Path("artifacts/positive-control-census.json")
ROWS = []
for metrics in sorted(Path("mining-runs/ecliptic-multiepoch-pilot-v2/fields").glob("field-*/scans/*/matched-filter-scan-metrics-*.json")):
    field = metrics.parts[-4]
    epoch = metrics.parts[-2]
    m = json.loads(metrics.read_text())
    ra = m.get("center_ra_deg") or m.get("center_ra")
    dec = m.get("center_dec_deg") or m.get("center_dec")
    if ra is None:
        continue
    jd = m["reference_epoch_btjd"] + 2457000.0
    params = urllib.parse.urlencode({"ra": ra, "dec": dec, "rd": 0.4, "epoch": f"{jd:.5f}"})
    url = "https://ssp.imcce.fr/webservices/skybot/api/conesearch.php?" + params
    try:
        data = urllib.request.urlopen(url, timeout=120).read()
        table = vot_parse(__import__("io").BytesIO(data)).get_first_table()
        names = [str(x) for x in table.array["NAME"].data] if "NAME" in table.array.dtype.names else []
        rows = []
        for row in table.array:
            rec = {k: (float(row[k]) if row[k] == row[k] else None) for k in row.dtype.names if row.dtype.names}
            rows.append(rec)
        n = len(table.array)
        bright = [r for r in rows if r.get("MV") is not None and r["MV"] == r["MV"] and r["MV"] <= 23.5]
        ROWS.append({
            "field": field, "epoch": epoch, "jd": jd, "ra": ra, "dec": dec,
            "object_count": n,
            "bright_objects": [
                {"name": str(r.get("NAME", "")), "mv": r.get("MV"), "ra": r.get("RA"), "dec": r.get("DEC"),
                 "class": str(r.get("TYPE", r.get("CLASS", "")))}
                for r in bright
            ],
        })
        print(field, epoch, "objects:", n, "bright(mv<=23.5):", len(bright), flush=True)
    except Exception as exc:
        ROWS.append({"field": field, "epoch": epoch, "error": str(exc)})
        print(field, epoch, "error", exc, flush=True)

OUT.write_text(json.dumps({"schema": "positive-control-census-v1", "fields": ROWS}, indent=1, sort_keys=True) + "\n")
print("written", OUT)
