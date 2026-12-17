"""Stage-2 driver: acquire ZTF cutouts for a production candidate fan and shift-stack scan.

Prototype for item 19. For each exposure in the discovery-contemporaneous season,
the cutout center tracks the central-rho fan position at that exposure's own epoch
(within-season apparent motion is ~88 arcsec/day for this candidate class, so fixed
centers are impossible). Scan trials = rho grid x velocity-perturbation grid, the
perturbations applied to the scan detection velocity before inversion so the
observer-path correction stays consistent. Controls are constant-offset rings in
the same shifted stacks.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import moving_followup as mf  # noqa: E402
from tess_ephemeris import TessEphemeris  # noqa: E402
from ztf_confirmation import (  # noqa: E402
    GeocentricEphemeris, ensure_discovery_wcs, load_json,
)
from ztf_cross_filter_check import masked_local_inverse_variance  # noqa: E402
from ztf_posterior_scan import (  # noqa: E402
    ZTF_CD_INVERSE, centered_detection_score, control_offsets_pixel, moving_frame_stack, sky_offset_to_pixels,
)
from ztf_validate import download_cutout, footprint_contains, query_ztf_metadata_tap  # noqa: E402

BASE = Path(__file__).parent
V2 = BASE / "mining-runs" / "ecliptic-multiepoch-pilot-v2"
EPHEMERIS_CACHE = BASE / "tess-ephemeris-cache"
CUTOUT_CACHE = BASE / "ztf-confirmation-cutout-cache"
OUT = BASE / "artifacts" / "ztf-confirmation-scan-field009-rank3.json"
CUTOUT_SIZE_ARCSEC = 400
ZTF_PIXEL_ARCSEC = 1.01


def propagate_state(state, geo, tangent_reference, target_btjd):
    """Linear+parallax apparent position of one scan-inverted state at target epoch."""
    dt = float(target_btjd) - state["reference_epoch_btjd"]
    xi = state["heliocentric_reference_xi_deg"] + state["heliocentric_rate_xi_deg_day"] * dt
    eta = state["heliocentric_reference_eta_deg"] + state["heliocentric_rate_eta_deg_day"] * dt
    jd = float(target_btjd) + 2457000.0
    ep = mf.observer_projection(geo, jd, tangent_reference)
    xi_app = xi - float(state["parallax_deg"]) * float(ep[0])
    eta_app = eta - float(state["parallax_deg"]) * float(ep[1])
    cos_dec = np.cos(np.radians(tangent_reference["dec_deg"]))
    ra = (float(tangent_reference["ra_deg"]) + xi_app / cos_dec) % 360.0
    dec = float(tangent_reference["dec_deg"]) + eta_app
    return {"ra_deg": float(ra), "dec_deg": float(dec), "xi_deg": float(xi_app), "eta_deg": float(eta_app)}


def main():
    started = time.time()
    smoke = "--smoke" in sys.argv
    cand = {"field": "field-009", "batch": "followup-batch-s69", "rank": 3, "discovery_sector": 69}
    cand_dir = V2 / "campaign" / cand["field"] / cand["batch"] / f"candidate-rank-{cand['rank']}"
    plan = load_json(cand_dir / "moving-followup-response-plan.json")
    scan_metrics = load_json(V2 / "fields" / cand["field"] / "scans" / "s69" / "matched-filter-scan-metrics-s69.json")
    scan_metrics["sector"] = cand["discovery_sector"]
    detection = plan["detection"]
    rho_grid = [float(v) for v in plan["rho_grid_au"]]
    tangent_reference = {"ra_deg": float(scan_metrics["center_ra"]), "dec_deg": float(scan_metrics["center_dec"])}
    ref_btjd = float(scan_metrics["reference_epoch_btjd"])

    discovery_wcs, _ = ensure_discovery_wcs(scan_metrics)
    tess_ephemeris = TessEphemeris.load_windows(
        [(ref_btjd + 2457000.0 - 15.0, 2460600.0)],
        cache_dir=EPHEMERIS_CACHE, step_hours=3.0, cache_only=False,
    )
    geo = GeocentricEphemeris()

    # velocity covariance from the tracklet response, in scan px/day units
    response = load_json(cand_dir / "tracklet-response.json")
    covariance = np.asarray(response["velocity_response"]["linearized_covariance_px_day2"], dtype=float)
    eigvals, eigvecs = np.linalg.eigh(covariance)
    sigma_major, sigma_minor = float(np.sqrt(max(eigvals))), float(np.sqrt(min(eigvals)))
    print(f"velocity sigma px/day major {sigma_major:.4f} minor {sigma_minor:.4f}", flush=True)

    # invert central-rho state; the track central positions guide acquisition
    center_rho = rho_grid[len(rho_grid) // 2]
    center_state = mf.scan_truth_from_detection(
        detection, scan_metrics, discovery_wcs, tess_ephemeris, tangent_reference, distance_au=center_rho,
    )

    # metadata: 2023 season around the fan center
    probe = propagate_state(center_state, geo, tangent_reference, ref_btjd)
    cache = BASE / "ztf-confirmation-metadata-cache"
    rows = query_ztf_metadata_tap(
        probe["ra_deg"], probe["dec_deg"], 0.8, ref_btjd + 2457000.0 - 60.0, ref_btjd + 2457000.0 + 60.0,
        cache / "ztf-meta-field009-r3-2023.csv",
    )
    rows = [r for r in rows if r.get("filtercode") == "zr" and float(r.get("seeing", 99)) < 3.5 and float(r.get("maglimit", 0)) > 19.0]
    rows.sort(key=lambda r: float(r["obsjd"]))
    if smoke:
        rows = rows[:40]
    print("exposures selected:", len(rows), flush=True)

    # acquire cutouts tracking the central-rho position at each exposure epoch
    CUTOUT_CACHE.mkdir(exist_ok=True)
    images = []
    kept = []
    for row in rows:
        jd = float(row["obsjd"])
        pos = propagate_state(center_state, geo, tangent_reference, jd - 2457000.0)
        try:
            path = download_cutout(row, pos["ra_deg"], pos["dec_deg"], CUTOUT_SIZE_ARCSEC, CUTOUT_CACHE)
        except Exception as exc:
            print("download failed", row.get("filefracday"), type(exc).__name__, flush=True)
            continue
        images.append((path, pos, row))
        kept.append({"filefracday": row["filefracday"], "jd": jd, "ra_pred": pos["ra_deg"], "dec_pred": pos["dec_deg"]})
    print("cutouts acquired:", len(images), flush=True)
    if len(images) < 5:
        raise SystemExit("too few cutouts; aborting")

    # build cube, verifying shape/orientation consistency
    from astropy.io import fits as afits
    arrays = []
    final_rows = []
    for path, pos, row in images:
        with afits.open(path) as hdul:
            data = None
            for hdu in hdul:
                if getattr(hdu, "data", None) is not None and getattr(hdu.data, "ndim", 0) == 2:
                    data = np.asarray(hdu.data, dtype=float)
                    break
            if data is None:
                continue
        arrays.append(data)
        final_rows.append({"jd": float(row["obsjd"]), "ra_pred": pos["ra_deg"], "dec_pred": pos["dec_deg"],
                           "filefracday": row["filefracday"]})
    shapes = [a.shape for a in arrays]
    print("cutout shapes:", set(shapes), flush=True)
    if not shapes:
        raise SystemExit("no cutouts")
    full = max(set(shapes), key=shapes.count)
    # pad edge-clipped cutouts with NaN to the modal shape: clipping only affects the
    # outer ring far from the object-centered track, and the inverse-variance machinery
    # already treats NaN as zero weight, so partial frames degrade gracefully
    padded = []
    clipped_count = 0
    for a, fr in zip(arrays, final_rows):
        if a.shape == full:
            padded.append(a)
            continue
        clipped_count += 1
        canvas = np.full(full, np.nan)
        # IRSA cutouts clip at the silicon edge on the side away from the requested
        # center; the center pixel stays near the middle of the returned array, so
        # center-align rather than corner-align the padding
        oy = (full[0] - a.shape[0]) // 2
        ox = (full[1] - a.shape[1]) // 2
        canvas[oy:oy + a.shape[0], ox:ox + a.shape[1]] = a
        padded.append(canvas)
    if clipped_count:
        print(f"padded {clipped_count} edge-clipped cutouts with NaN", flush=True)
    arrays = padded
    cube = np.stack(arrays)
    clipped, inverse_variance, mask = masked_local_inverse_variance(cube, final_rows)

    # trials: rho grid x velocity perturbations along both covariance eigen-directions
    trials = []
    sigma_steps = [0.0] if smoke else [-2.0, -1.0, 0.0, 1.0, 2.0]
    for rho in rho_grid:
        for s1 in sigma_steps:
            for s2 in (sigma_steps if not smoke else [0.0]):
                dv = eigvecs[:, -1] * (s1 * sigma_major) + eigvecs[:, 0] * (s2 * sigma_minor)
                trial_detection = dict(detection)
                trial_detection["vx"] = float(detection["vx"]) + float(dv[0])
                trial_detection["vy"] = float(detection["vy"]) + float(dv[1])
                state = mf.scan_truth_from_detection(
                    trial_detection, scan_metrics, discovery_wcs, tess_ephemeris, tangent_reference,
                    distance_au=float(rho),
                )
                trials.append({"rho_au": float(rho), "dv_sigma": [s1, s2], "state": state})
    print("trials:", len(trials), flush=True)

    cd_inverse = ZTF_CD_INVERSE
    controls = control_offsets_pixel()

    def scan_trial(trial):
        dx = []
        dy = []
        for row in final_rows:
            pos = propagate_state(trial["state"], geo, tangent_reference, row["jd"] - 2457000.0)
            ox, oy, _, _ = sky_offset_to_pixels(pos["ra_deg"], pos["dec_deg"], row["ra_pred"], row["dec_pred"], cd_inverse=cd_inverse)
            dx.append(ox)
            dy.append(oy)
        stacked = moving_frame_stack(clipped, inverse_variance, np.array(dx), np.array(dy), subpixel=True)
        target = centered_detection_score(stacked, subpixel_center=True)
        control_max = 0.0
        control_scores = []
        for ctl in controls[:12]:
            stacked_c = moving_frame_stack(
                clipped, inverse_variance, np.array(dx) + ctl["dx"], np.array(dy) + ctl["dy"], subpixel=True,
            )
            score = centered_detection_score(stacked_c, subpixel_center=True)
            z = score.get("z") or 0.0
            control_scores.append(float(z))
            control_max = max(control_max, float(z))
        return {
            "rho_au": trial["rho_au"], "dv_sigma": trial["dv_sigma"],
            "target": target, "control_max_z": control_max,
            "margin": float((target.get("z") or 0.0) - control_max),
        }

    results = [scan_trial(t) for t in trials]
    results.sort(key=lambda r: -(r["target"].get("z") or -np.inf))
    best = results[0]
    print("best z", best["target"].get("z"), "margin", best["margin"], "rho", best["rho_au"], flush=True)

    artifact = {
        "schema": "ztf-confirmation-scan-v1",
        "candidate": cand,
        "smoke": smoke,
        "exposures": len(final_rows),
        "cutout_size_arcsec": CUTOUT_SIZE_ARCSEC,
        "velocity_sigma_px_day": {"major": sigma_major, "minor": sigma_minor},
        "trials": len(trials),
        "best": {k: v for k, v in best.items() if k != "state"},
        "top5": [{k: v for k, v in r.items() if k != "state"} for r in results[:5]],
        "runtime_seconds": time.time() - started,
    }
    OUT.write_text(json.dumps(artifact, indent=2, allow_nan=True))
    print("written", OUT, flush=True)


if __name__ == "__main__":
    main()
