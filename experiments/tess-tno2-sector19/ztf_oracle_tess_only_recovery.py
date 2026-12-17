"""End-to-end strict oracle: TESS-only inputs -> Lambert orbit -> ZTF scan recovery.

Uses ONLY the three blind TESS chain epochs (s19/s59/s73 positions+rates) to fit
distance-parameterized Lambert-arc orbits, propagates the best physical solution
into the z2023zr season, and shift-stack scans the real archive cube. Recovery of
the known object above scan controls demonstrates the confirmation half of the
cross-archive architecture with no non-TESS information.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from orbit_fit import (
    PALOMAR_COORDINATES,
    SkyObservation,
    dense_two_body_span,
    direction_light_time,
    json_ready,
    ra_dec,
    scan_lambert_chain,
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

BASE = Path(__file__).parent
OUT = BASE / "artifacts" / "ztf-oracle-tess-only-recovery.json"


def state_pixel_track(state, rows):
    jd0 = float(state["jd"])
    r0 = np.array(state["r_au"], dtype=float)
    v0 = np.array(state["v_au_day"], dtype=float)
    jd_values = [float(row["jd"]) for row in rows]
    dense = dense_two_body_span(
        r0, v0,
        min(jd_values) - jd0 - 1.0,
        max(jd_values) - jd0 + 1.0,
        planetary=True,
        reference_jd=jd0,
    )
    observer_cache = {}
    dx, dy, sky = [], [], []
    for row in rows:
        jd = float(row["jd"])
        key = round(jd, 8)
        if key not in observer_cache:
            position, velocity = topocentric_observer_state_ecliptic(key, *PALOMAR_COORDINATES)
            observer_cache[key] = SkyObservation(
                "ztf-palomar", key, 0.0, 0.0, 0.0, 0.0,
                observer_position_ecliptic_au=tuple(float(x) for x in position),
                observer_velocity_ecliptic_au_day=tuple(float(x) for x in velocity),
            )
        direction, _ = direction_light_time(dense, jd0, jd, observation=observer_cache[key])
        ra, dec = ra_dec(direction)
        x, y, east, north = sky_offset_to_pixels(
            ra, dec, row["ra_pred"], row["dec_pred"], cd_inverse=row_cd_inverse(row)
        )
        dx.append(x)
        dy.append(y)
        sky.append({"jd": jd, "ra_deg": ra, "dec_deg": dec, "dx_pixel": x, "dy_pixel": y})
    return np.array(dx), np.array(dy), sky


def scan_track(cube, inverse_variance, dx, dy):
    target_stack = moving_frame_stack(cube, inverse_variance, dx, dy, subpixel=True)
    target = centered_detection_score(target_stack)
    control_zs = []
    for control in control_offsets_pixel():
        cstack = moving_frame_stack(
            cube, inverse_variance, dx + control["dx"], dy + control["dy"], subpixel=True
        )
        score = centered_detection_score(cstack)
        if score["z"] is not None:
            control_zs.append(score["z"])
    return target, (float(np.max(control_zs)) if control_zs else None)


def main():
    started = time.time()
    joint = json.loads((BASE / "orbit-state-posterior-joint-imagelevel.json").read_text())
    tess_rows = [row for row in joint["input_observations"] if row["label"] in ("s19", "s59", "s73")]
    print("TESS-only observations:", [r["label"] for r in tess_rows], flush=True)
    observations = [SkyObservation(**row) for row in tess_rows]

    print("running Lambert chain scan (TESS-only, distance-parameterized)...", flush=True)
    chain = scan_lambert_chain(observations)
    best = chain["best"]
    print("best chi2:", round(best["chi2"], 2), "rho:", best["rho1_au"], best["rho2_au"], flush=True)
    print("elements a/e/i/q:", {k: round(float(best["elements"][k]), 3) for k in ("a_au", "e", "i_deg", "q_au") if k in best["elements"]}, flush=True)

    cube_raw, rows = load_exposures(
        BASE / "ztf-extended-validation" / "ztf-extended-stacks.npz",
        BASE / "ztf-extended-validation" / "ztf-extended-validation-metrics.json",
        groups=["2023"],
    )
    cube, inverse_variance, mask = masked_local_inverse_variance(cube_raw, rows)

    state = best["initial_state_ecliptic"]
    dx, dy, sky = state_pixel_track(state, rows)
    target, control_max = scan_track(cube, inverse_variance, dx, dy)
    print("z2023 scan along TESS-only orbit: target z", target["z"], "control max", control_max, flush=True)
    print("mean abs pixel shift:", round(float(np.mean(np.hypot(dx, dy))), 2), flush=True)

    artifact = {
        "schema": "ztf-oracle-tess-only-recovery-v1",
        "strictness": "scan inputs derived ONLY from the three blind TESS chain epochs; no PS1/INT/MPEC information",
        "tess_observations": [r["label"] for r in tess_rows],
        "lambert_chain": {
            "best_chi2": best["chi2"],
            "best_rho1_au": best["rho1_au"],
            "best_rho2_au": best["rho2_au"],
            "elements": best["elements"],
            "grid_best_physical": chain.get("best_grid_physical"),
        },
        "ztf_scan": {
            "group": "2023zr",
            "exposure_count": len(rows),
            "target": target,
            "control_max_z": control_max,
            "mean_abs_shift_pixel": float(np.mean(np.hypot(dx, dy))),
            "max_abs_shift_pixel": float(np.max(np.hypot(dx, dy))),
            "track": sky,
        },
        "runtime_seconds": time.time() - started,
    }
    OUT.write_text(json.dumps(json_ready(artifact), indent=2, allow_nan=True))
    print("written", OUT, flush=True)


if __name__ == "__main__":
    main()
