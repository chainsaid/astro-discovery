"""Measure detection-z response to velocity error in the z2023zr cube.

Tests the critical architecture question: how fatal is transferring the wrong
velocity vector to a ZTF confirmation scan? The TESS-chain heliocentric rate
differs from the geocentric apparent rate by ~43 arcsec/day at opposition.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from ztf_posterior_scan import (
    centered_detection_score,
    control_offsets_pixel,
    load_exposures,
    moving_frame_stack,
    sky_offset_to_pixels,
    row_cd_inverse,
)
from ztf_cross_filter_check import masked_local_inverse_variance

BASE = Path(__file__).parent
OUT = BASE / "artifacts" / "ztf-oracle-velocity-response.json"


def main():
    started = time.time()
    cube_raw, rows = load_exposures(
        BASE / "ztf-extended-validation" / "ztf-extended-stacks.npz",
        BASE / "ztf-extended-validation" / "ztf-extended-validation-metrics.json",
        groups=["2023"],
    )
    cube, inverse_variance, mask = masked_local_inverse_variance(cube_raw, rows)
    jds = np.array([row["jd"] for row in rows])
    jd_ref = float(np.mean(jds))

    # truth track from the official scan-validated positions (first/last exposure)
    official = json.loads((BASE / "ztf-2023-official-track-zr-metrics.json").read_text())["official_track"]
    t0, tN = official[0], official[-1]
    dt = tN["jd"] - t0["jd"]
    cosd = np.cos(np.radians(t0["dec_deg"]))
    v_east = ((tN["ra_deg"] - t0["ra_deg"]) * cosd) / dt  # deg/day east
    v_north = (tN["dec_deg"] - t0["dec_deg"]) / dt
    # truth position at reference epoch: interpolate official track
    off_jds = np.array([p["jd"] for p in official])
    ra_ref = float(np.interp(jd_ref, off_jds, [p["ra_deg"] for p in official]))
    dec_ref = float(np.interp(jd_ref, off_jds, [p["dec_deg"] for p in official]))

    results = []
    offsets_arcsec_day = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 43.0]
    for offset in offsets_arcsec_day:
        # apply the velocity error along east (the dominant axis of the transfer error);
        # truth positions per exposure come from interpolating the official track,
        # since opposition-season parallax curvature defeats any linear track model
        err_east = offset / 3600.0  # deg/day
        dx, dy = [], []
        for row in rows:
            dtrow = row["jd"] - jd_ref
            ra_true = float(np.interp(row["jd"], off_jds, [p["ra_deg"] for p in official]))
            dec_true = float(np.interp(row["jd"], off_jds, [p["dec_deg"] for p in official]))
            ra = ra_true + (err_east * dtrow) / cosd
            dec = dec_true
            x, y, east, north = sky_offset_to_pixels(
                ra, dec, row["ra_pred"], row["dec_pred"], cd_inverse=row_cd_inverse(row)
            )
            dx.append(x)
            dy.append(y)
        dx = np.array(dx) - np.mean(dx)
        dy = np.array(dy) - np.mean(dy)
        stack = moving_frame_stack(cube, inverse_variance, dx, dy, subpixel=True)
        target = centered_detection_score(stack)
        # controls only for the zero-offset case
        control_max = None
        if offset == 0.0:
            cs = []
            for control in control_offsets_pixel():
                cstack = moving_frame_stack(
                    cube, inverse_variance, dx + control["dx"], dy + control["dy"], subpixel=True
                )
                score = centered_detection_score(cstack)
                if score["z"] is not None:
                    cs.append(score["z"])
            control_max = float(np.max(cs)) if cs else None
        results.append({
            "velocity_error_east_arcsec_day": offset,
            "target_z": target["z"],
            "center_z": target["center_z"],
            "max_abs_shift_pixel": float(np.max(np.hypot(dx, dy))),
            "control_max_z": control_max,
        })
        print(f"offset {offset:5.1f} arcsec/day -> z {target['z']}", flush=True)

    artifact = {
        "schema": "ztf-oracle-velocity-response-v1",
        "group": "2023zr",
        "exposure_count": int(len(rows)),
        "season_baseline_days": float(jds.max() - jds.min()),
        "truth_rate_arcsec_day": {
            "east": float(v_east * 3600), "north": float(v_north * 3600),
            "total": float(np.hypot(v_east, v_north) * 3600),
        },
        "tess_transfer_error_arcsec_day": 42.8,
        "results": results,
        "runtime_seconds": time.time() - started,
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(artifact, indent=2))
    print("written", OUT)


if __name__ == "__main__":
    main()
