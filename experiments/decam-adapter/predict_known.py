"""Predict pixel positions of known asteroids (SkyBoT) in each frame of a
series, for positive-control crossmatch after scanning."""
import json
import sys
from pathlib import Path

import numpy as np
from astropy.time import Time


def radec_hms_to_deg(hms, dms):
    # "01 59 45.3419" -> deg ; "-00 02 6.936" -> deg
    h, m, s = [float(v) for v in hms.split()]
    ra = 15.0 * (h + m / 60 + s / 3600)
    parts = dms.split()
    sign = -1 if parts[0].startswith("-") else 1
    d = abs(float(parts[0]))
    dec = sign * (d + float(parts[1]) / 60 + float(parts[2]) / 3600)
    return ra, dec


def predict_positions(skybot_obj, metas, wcs_per_frame, cutout_origins):
    """Propagate linear rates from the skybot epoch to each frame epoch,
    convert to cutout pixels. Returns list of (frame_idx, x, y) or None."""
    ra0, dec0 = radec_hms_to_deg(skybot_obj["RA (hms)"], skybot_obj["DEC (dms)"])
    dra = float(skybot_obj["dRA (arcsec/h)"]) / 3600.0  # deg per hour
    ddec = float(skybot_obj["dDEC (arcsec/h)"]) / 3600.0
    t0 = Time(skybot_obj["epoch_isot"], format="isot").jd if "epoch_isot" in skybot_obj else None
    out = []
    for i, m in enumerate(metas):
        t = Time(m["date_obs"].replace(" ", "T")[:19], format="isot").jd
        dh = (t - t0) * 24.0
        ra = ra0 + dra * dh
        dec = dec0 + ddec * dh
        x, y = wcs_per_frame[i].all_world2pix(ra, dec, 0)
        x -= cutout_origins[i][0]
        y -= cutout_origins[i][1]
        out.append((i, float(x), float(y)))
    return out


def series_wcs(series):
    """Per-frame WCS and cutout origins from the json sidecars."""
    metas = []
    for jf in sorted(Path(series).glob("cutout-*.json")):
        metas.append(json.loads(jf.read_text()))
    return metas


if __name__ == "__main__":
    metas = series_wcs(sys.argv[1] if len(sys.argv) > 1 else Path.home() / "big-121020")
    print(f"{len(metas)} frame metas loaded")
