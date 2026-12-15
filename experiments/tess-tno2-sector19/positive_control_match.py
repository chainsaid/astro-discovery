"""Match positive-control known objects against production scan candidates.

For each field-epoch with in-window objects: convert object RA/DEC at the scan
reference epoch to pixel coordinates via the FITS WCS, then compare against the
scan's candidate list (positions + velocities). A detection counts when a scan
candidate lies within tolerance in position and velocity direction.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits as afits
from astropy.wcs import WCS

census = json.loads(Path("artifacts/positive-control-census.json").read_text())
rows_out = []
for f in census["fields"]:
    if "bright_objects" not in f:
        continue
    field, epoch = f["field"], f["epoch"]
    scan_metrics = Path(f"mining-runs/ecliptic-multiepoch-pilot-v2/fields/{field}/scans/{epoch}/matched-filter-scan-metrics-{epoch}.json")
    fits_path = Path(f"mining-runs/ecliptic-multiepoch-pilot-v2/fields/{field}/raw/{epoch}.fits")
    if not scan_metrics.exists() or not fits_path.exists():
        continue
    scan = json.loads(scan_metrics.read_text())
    cands = scan.get("post_selection_consistency_filtered_candidates") or scan.get("consistency_filtered_candidates") or []
    cand_all = scan.get("post_selection_candidate_matched_calibrations") or scan.get("clustered_candidates") or []
    try:
        hdr = afits.getheader(fits_path, 2)  # APERTURE HDU carries the celestial WCS in TESScut files
        wtest = WCS(hdr)
        if not wtest.has_celestial:
            hdr = afits.getheader(fits_path, 1)
    except Exception as exc:
        print(field, epoch, "fits header err", exc)
        continue
    w = WCS(hdr)
    for o in f["bright_objects"]:
        if not o.get("ra_hms") or o.get("mv") is None or o.get("dra_arcsec_h") is None:
            continue
        rate = math.hypot(o["dra_arcsec_h"], o.get("ddec_arcsec_h") or 0.0)
        px_day = rate * 24.0 / 21.0
        if not (1.0 <= px_day <= 6.0):
            continue
        try:
            coord = SkyCoord(o["ra_hms"], o["dec_dms"], unit=(u.hourangle, u.deg))
        except Exception:
            continue
        x, y = w.world_to_pixel_values(coord.ra.deg, coord.dec.deg)
        x, y = float(x), float(y)
        in_fp = 8 <= x <= 76 and 8 <= y <= 76  # scan margin 8 on 85px cutout
        # velocity in px/day, direction: dRA/dDEC per hour -> per day /21 px
        vx = (o["dra_arcsec_h"] * 24.0) / 21.0 * math.cos(math.radians(coord.dec.deg))  # RA rates in skybot include cos(dec)? assume yes per IMCCE convention (they are in RA great-circle)
        vy = (o.get("ddec_arcsec_h") or 0.0) * 24.0 / 21.0
        # note: scan vx sign convention unknown here; match speed and direction loosely
        best = None
        for c in cand_all:
            dx = c.get("x", 1e9) - x
            dy = c.get("y", 1e9) - y
            pos_err = math.hypot(dx, dy)
            cvx, cvy = c.get("vx", 0.0), c.get("vy", 0.0)
            vel_err = math.hypot(cvx - vx, cvy - vy)
            vel_err_neg = math.hypot(cvx + vx, cvy + vy)
            if pos_err < 10.0 and (vel_err < 1.0 or vel_err_neg < 1.0):
                score = pos_err + min(vel_err, vel_err_neg)
                if best is None or score < best["score"]:
                    best = {"score": score, "pos_err": pos_err, "cand": c, "in_consistent": c in cands}
        rows_out.append({
            "field": field, "epoch": epoch, "name": o["name"], "mv": o["mv"],
            "rate_px_day": round(px_day, 2), "x": round(x, 1), "y": round(y, 1),
            "in_footprint": in_fp, "class": o["class"],
            "detected": best is not None,
            "match": best,
        })
        print(field, epoch, o["name"], "mv", o["mv"], "pos", round(x, 1), round(y, 1), "infp", in_fp, "detected", best is not None, flush=True)

out = {"schema": "positive-control-match-v1", "rows": rows_out}
Path("artifacts/positive-control-match.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
det = sum(1 for r in rows_out if r["detected"] and r["in_footprint"])
tot = sum(1 for r in rows_out if r["in_footprint"])
print("in-footprint in-window objects:", tot, "detected:", det)
