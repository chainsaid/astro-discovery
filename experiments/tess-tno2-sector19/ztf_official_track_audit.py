"""Post-designation scan of ZTF cubes along the official MPEC orbit.

This diagnostic asks why a season is systematics-limited. It uses current
post-discovery orbital truth and therefore must never be counted as independent
blind validation evidence.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from mpec_orbit_diagnostic import official_mpec_state
from orbit_fit import (
    PALOMAR_COORDINATES,
    SkyObservation,
    dense_two_body_span,
    direction_light_time,
    json_ready,
    ra_dec,
    topocentric_observer_state_ecliptic,
)
from ztf_cross_filter_check import masked_local_inverse_variance
from ztf_posterior_scan import (
    centered_detection_score,
    control_offsets_pixel,
    load_exposures,
    moving_frame_stack,
    row_cd_inverse,
    sky_offset_to_pixels,
)

MPEC_EPOCH_JD = 2461200.5


def official_pixel_track(rows, topocentric=True):
    official_r, official_v = official_mpec_state()
    jd_values = [float(row["jd"]) for row in rows]
    dense = dense_two_body_span(
        official_r,
        official_v,
        min(jd_values) - MPEC_EPOCH_JD - 1.0,
        max(jd_values) - MPEC_EPOCH_JD + 1.0,
        planetary=True,
        reference_jd=MPEC_EPOCH_JD,
    )
    dx = []
    dy = []
    sky = []
    observer_cache = {}
    for row in rows:
        jd = float(row["jd"])
        observation = None
        if topocentric:
            key = round(jd, 8)
            if key not in observer_cache:
                position, velocity = topocentric_observer_state_ecliptic(jd, *PALOMAR_COORDINATES)
                observer_cache[key] = SkyObservation(
                    "ztf-palomar",
                    jd,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    observer_position_ecliptic_au=tuple(float(x) for x in position),
                    observer_velocity_ecliptic_au_day=tuple(float(x) for x in velocity),
                )
            observation = observer_cache[key]
        direction, _ = direction_light_time(
            dense, MPEC_EPOCH_JD, jd, observation=observation
        )
        ra, dec = ra_dec(direction)
        x, y, east, north = sky_offset_to_pixels(
            ra, dec, row["ra_pred"], row["dec_pred"], cd_inverse=row_cd_inverse(row)
        )
        dx.append(x)
        dy.append(y)
        sky.append({
            "jd": jd,
            "ra_deg": ra,
            "dec_deg": dec,
            "dx_pixel": x,
            "dy_pixel": y,
            "east_offset_arcsec": east,
            "north_offset_arcsec": north,
        })
    return np.array(dx), np.array(dy), sky


def scan_fixed_track(cube, inverse_variance, dx, dy):
    target = centered_detection_score(
        moving_frame_stack(cube, inverse_variance, dx, dy, subpixel=True),
        subpixel_center=True,
    )
    controls = []
    for control in control_offsets_pixel():
        score = centered_detection_score(
            moving_frame_stack(
                cube, inverse_variance,
                dx + control["dx"], dy + control["dy"],
                subpixel=True,
            ),
            subpixel_center=True,
        )
        score.update(control)
        controls.append(score)
    finite = [row["z"] for row in controls if row["z"] is not None]
    finite_center = [row["center_z"] for row in controls if row["center_z"] is not None]
    return {
        "target": target,
        "control_max_z": float(np.max(finite)) if finite else None,
        "control_center_max_z": float(np.max(finite_center)) if finite_center else None,
        "control_median_z": float(np.median(finite)) if finite else None,
        "controls": controls,
    }


def audit(args):
    cube, rows = load_exposures(args.stacks, args.validation_metrics, groups=[args.group])
    clipped, inverse_variance, mask = masked_local_inverse_variance(cube, rows)
    dx, dy, sky = official_pixel_track(rows)
    scan = scan_fixed_track(clipped, inverse_variance, dx, dy)
    distances = np.hypot(dx, dy)
    output = {
        "mode": "post-designation official-MPEC-track ZTF systematics audit; not independent validation evidence",
        "group": str(args.group),
        "stacks": str(args.stacks),
        "validation_metrics": str(args.validation_metrics),
        "exposure_count": int(len(rows)),
        "obsdates": [row["obsdate"] for row in rows],
        "official_track": sky,
        "official_track_offset_pixels": {
            "first_xy": [float(dx[0]), float(dy[0])],
            "last_xy": [float(dx[-1]), float(dy[-1])],
            "max_abs_x": float(np.max(np.abs(dx))),
            "max_abs_y": float(np.max(np.abs(dy))),
            "max_radius": float(np.max(distances)),
            "x_span": float(np.max(dx) - np.min(dx)),
            "x_slope_per_day": float((dx[-1] - dx[0]) / (float(rows[-1]["jd"]) - float(rows[0]["jd"]))),
            "y_slope_per_day": float((dy[-1] - dy[0]) / (float(rows[-1]["jd"]) - float(rows[0]["jd"]))),
        },
        "scan": scan,
        "artifact_masked_entry_fraction": float(np.count_nonzero(mask) / mask.size),
        "limitations": [
            "The official MPEC orbit is post-discovery truth in this reproduction, so this audit diagnoses systematics but cannot lower blind false-alarm probability or count as independent validation.",
            "Displaced-track controls reuse the same finite noise realizations and are not a calibrated global false-alarm probability.",
        ],
    }
    args.out.write_text(json.dumps(json_ready(output), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(json_ready({
        "target_z": scan["target"]["z"],
        "target_center_z": scan["target"]["center_z"],
        "control_max_z": scan["control_max_z"],
        "track_first_xy": output["official_track_offset_pixels"]["first_xy"],
        "track_last_xy": output["official_track_offset_pixels"]["last_xy"],
    }), separators=(",", ":"), allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stacks", type=Path, required=True)
    parser.add_argument("--validation-metrics", type=Path, required=True)
    parser.add_argument("--group", required=True)
    parser.add_argument("--out", type=Path, default=Path("ztf-official-track-audit-metrics.json"))
    args = parser.parse_args()
    audit(args)


if __name__ == "__main__":
    main()
