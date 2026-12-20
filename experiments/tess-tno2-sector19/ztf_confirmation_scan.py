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
if "--inject-flux-sigma" in sys.argv:
    OUT = BASE / "artifacts" / "ztf-confirmation-injection-field009-rank3.json"
if "--smoke" in sys.argv:
    OUT = OUT.with_name(OUT.stem + "-smoke" + OUT.suffix)
if "--out" in sys.argv:
    OUT = Path(sys.argv[sys.argv.index("--out") + 1])
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from astro_discovery.mining.instruments import load_instrument  # noqa: E402

INSTRUMENT = load_instrument("ztf")
CUTOUT_SIZE_ARCSEC = INSTRUMENT.cutout_size
ZTF_PIXEL_ARCSEC = INSTRUMENT.pixel_scale_arcsec
DIFFERENCE_IMAGE_PRODUCT = INSTRUMENT.difference_image_product



def confirmation_inverse_variance(cube, rows, local_noise_size=11):
    """Noise weighting for confirmation scanning. Unlike the oracle prep
    (masked_local_inverse_variance), this does NOT mask single-frame bright pixels:
    confirmation targets can be bright in individual exposures, and the oracle's
    strong_residual_mask silently deleted exactly the signal we look for (proven by
    the 5-sigma injection test: perfect per-frame flux, zero stacked z). Static-sky
    repeats are still masked; single-frame transients survive to be judged by the
    per-frame consistency gate, which is the correct discriminator."""
    # NOTE limitation: sky_aligned_static_mask is applied to the padded canvas, which
    # registers frames only at integer-pixel precision (padding) and ignores the small
    # rotation/scale differences between cutout WCS transforms. Residuals slipping through
    # are caught downstream by the per-frame consistency gate (static residuals do not
    # follow the moving track consistently); fractional-pixel registration is future work.
    from ztf_orbit_refine import prepare_cube
    from ztf_posterior_scan import local_noise_maps, sky_aligned_static_mask
    clipped, _, noise = prepare_cube(cube)
    noise_for_mask = local_noise_maps(cube, noise, size=local_noise_size) if local_noise_size > 1 else noise
    mask = sky_aligned_static_mask(cube, noise_for_mask, rows, repeated_sigma=3.0, min_count=2)
    clipped[mask] = np.nan
    inverse_variance = np.where(
        np.isfinite(noise_for_mask), 1.0 / np.maximum(noise_for_mask, 1e-12) ** 2, 0.0
    )
    return clipped, inverse_variance, mask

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
    def argval(flag, default=None):
        return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default
    if "--plan" in sys.argv:
        plan_path = Path(argval("--plan"))
        metrics_path = Path(argval("--metrics"))
        sector = int(argval("--sector"))
        cand = {"field": argval("--field", plan_path.parts[-4]), "batch": plan_path.parts[-3],
                "rank": int(plan_path.parts[-2].split("-")[-1].lstrip("r")), "discovery_sector": sector}
        cand_dir = plan_path.parent
        plan = load_json(plan_path)
        scan_metrics = load_json(metrics_path)
        scan_metrics["sector"] = sector
    else:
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
    ref_jd = ref_btjd + 2457000.0
    tess_ephemeris = TessEphemeris.load_windows(
        [(ref_jd - 40.0, ref_jd + 40.0)],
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
    # corridor query: the object moves degrees within the season, so probe positions
    # every 20 days along the track and merge; small boxes are the reliable TAP pattern
    rows_by_key = {}
    for offset_days in range(-60, 61, 20):
        probe = propagate_state(center_state, geo, tangent_reference, ref_btjd + offset_days)
        sub = query_ztf_metadata_tap(
            probe["ra_deg"], probe["dec_deg"], 0.5,
            ref_btjd + offset_days + 2457000.0 - 12.0, ref_btjd + offset_days + 2457000.0 + 12.0,
            cache / f"ztf-meta-{cand['field']}-s{cand['discovery_sector']}-r{cand['rank']}-corr{offset_days:+d}.csv",
        )
        for r in sub:
            key = (r.get("filefracday"), r.get("ccdid"), r.get("qid"))
            rows_by_key[key] = r
    rows = list(rows_by_key.values())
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
        # silicon prefilter: the cutout service errors (500) for positions outside the
        # quadrant; checking the footprint first saves a doomed HTTP round trip each
        if not footprint_contains(row, pos["ra_deg"], pos["dec_deg"]):
            continue
        try:
            path = download_cutout(row, pos["ra_pred"] if False else pos["ra_deg"], pos["dec_deg"], CUTOUT_SIZE_ARCSEC, CUTOUT_CACHE, product=DIFFERENCE_IMAGE_PRODUCT)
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
    from astropy.wcs import WCS as AWCS
    arrays = []
    final_rows = []
    for path, pos, row in images:
        with afits.open(path) as hdul:
            hdu = hdul[0] if getattr(hdul[0].data, "ndim", 0) == 2 else next(
                (h for h in hdul[1:] if getattr(h.data, "ndim", 0) == 2), None)
            if hdu is None:
                continue
            data = np.asarray(hdu.data, dtype=float)
            fwcs = AWCS(hdu.header)
        # anchor: pixel position of the requested center in this frame's own WCS
        anchor = fwcs.world_to_pixel_values(pos["ra_deg"], pos["dec_deg"])
        cd = np.array([[fwcs.wcs.cd[0][0], fwcs.wcs.cd[0][1]], [fwcs.wcs.cd[1][0], fwcs.wcs.cd[1][1]]], dtype=float)             if fwcs.wcs.has_cd() else np.array([[-0.000281309, -2.67e-06], [2.64e-06, -0.000281288]])
        arrays.append(data)
        final_rows.append({"jd": float(row["obsjd"]), "ra_pred": pos["ra_deg"], "dec_pred": pos["dec_deg"],
                           "filefracday": row["filefracday"],
                           "anchor_x": float(anchor[0]), "anchor_y": float(anchor[1]),
                           "cd_inverse": np.linalg.inv(cd).tolist()})
    shapes = [a.shape for a in arrays]
    print("cutout shapes:", set(shapes), flush=True)
    if not shapes:
        raise SystemExit("no cutouts")
    full = (max(sh[0] for sh in shapes), max(sh[1] for sh in shapes))
    # pad edge-clipped cutouts with NaN to the modal shape: clipping only affects the
    # outer ring far from the object-centered track, and the inverse-variance machinery
    # already treats NaN as zero weight, so partial frames degrade gracefully
    padded = []
    clipped_count = 0
    for a, fr in zip(arrays, final_rows):
        if a.shape == full:
            fr["pad_x"] = 0.0
            fr["pad_y"] = 0.0
            padded.append(a)
            continue
        clipped_count += 1
        canvas = np.full(full, np.nan)
        # pad so the frame's WCS anchor (requested-center pixel) lands exactly on the
        # canvas geometric center; the fractional residual is tracked in the scan offsets
        cx = (full[1] - 1) / 2.0
        cy = (full[0] - 1) / 2.0
        ox = int(round(cx - fr["anchor_x"]))
        oy = int(round(cy - fr["anchor_y"]))
        ox = min(max(ox, 0), full[1] - a.shape[1])
        oy = min(max(oy, 0), full[0] - a.shape[0])
        canvas[oy:oy + a.shape[0], ox:ox + a.shape[1]] = a
        fr["pad_x"] = float(ox)
        fr["pad_y"] = float(oy)
        padded.append(canvas)
    if clipped_count:
        print(f"padded {clipped_count} edge-clipped cutouts with NaN", flush=True)
    arrays = padded
    # optional injection validation: add a synthetic constant-brightness mover along the
    # central-rho track (--inject-flux-sigma N, flux in units of local background sigma).
    # Pipeline must then recover it with high z AND pass the consistency gate — validates
    # scan machinery and gate thresholds end-to-end on real noise/artifacts.
    inject_sigma = 0.0
    if "--inject-flux-sigma" in sys.argv:
        inject_sigma = float(sys.argv[sys.argv.index("--inject-flux-sigma") + 1])
    if inject_sigma > 0:
        rng = np.random.default_rng(7)
        yy0, xx0 = np.indices(arrays[0].shape)
        for i, row in enumerate(final_rows):
            pos = propagate_state(center_state, geo, tangent_reference, row["jd"] - 2457000.0)
            fcd = np.asarray(row["cd_inverse"], dtype=float)
            ox, oy, _, _ = sky_offset_to_pixels(pos["ra_deg"], pos["dec_deg"], row["ra_pred"], row["dec_pred"], cd_inverse=fcd)
            cx = (arrays[i].shape[1] - 1) / 2.0
            cy = (arrays[i].shape[0] - 1) / 2.0
            obj_x = row["anchor_x"] + ox + row["pad_x"]
            obj_y = row["anchor_y"] + oy + row["pad_y"]
            finite = arrays[i][np.isfinite(arrays[i])]
            local_sigma = float(np.percentile(np.abs(finite - np.median(finite)), 68)) or 1.0
            flux_total = inject_sigma * local_sigma * 9.0  # spread over ~9px aperture
            yy, xx = np.indices(arrays[i].shape)
            r2 = (xx - obj_x) ** 2 + (yy - obj_y) ** 2
            psf = np.exp(-r2 / (2 * 1.3 ** 2))
            psf /= psf.sum()
            arrays[i] = arrays[i] + flux_total * psf
        print(f"injected synthetic mover at {inject_sigma}x local sigma along central track", flush=True)
    cube = np.stack(arrays)
    clipped, inverse_variance, mask = confirmation_inverse_variance(cube, final_rows)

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

    def measure_frame_flux(data, x, y):
        """NaN-safe aperture photometry at (x, y): aperture r=3 minus annulus-median,
        in units of annulus noise sigma. None when off-array or too few valid pixels."""
        h, w = data.shape
        if x < 12 or y < 12 or x >= w - 12 or y >= h - 12:
            return None
        yy, xx = np.indices(data.shape)
        r2 = (xx - x) ** 2 + (yy - y) ** 2
        ap = r2 <= 9.0
        ann = (r2 >= 64.0) & (r2 <= 144.0)
        if np.count_nonzero(ap & np.isfinite(data)) < 20 or np.count_nonzero(ann & np.isfinite(data)) < 50:
            return None
        ann_vals = data[ann & np.isfinite(data)]
        bg = float(np.median(ann_vals))
        sigma = float(np.std(ann_vals))
        if not np.isfinite(sigma) or sigma <= 0:
            return None
        # floor the noise normalization: in difference images the annulus can land on
        # an unusually quiet patch, inflating flux/sigma to meaningless values (one frame
        # measured 1.9 million sigma). Half the frame-global robust noise is the floor.
        finite = data[np.isfinite(data)]
        if len(finite) > 500:
            global_mad = float(np.median(np.abs(finite - np.median(finite)))) / 0.6744897501960817
            sigma = max(sigma, 0.5 * global_mad)
        # the aperture SUMS n_ap pixels: noise of the sum scales with sqrt(n_ap)
        # (independent-pixel approximation; correlated difference-image noise only
        # inflates it further, so this stays conservative)
        n_ap = int(np.count_nonzero(ap & np.isfinite(data)))
        sigma_sum = sigma * np.sqrt(max(n_ap, 1))
        return float(np.nansum(data[ap] - bg)) / sigma_sum

    def scan_trial(trial, with_controls=True):
        dx = []
        dy = []
        for row in final_rows:
            pos = propagate_state(trial["state"], geo, tangent_reference, row["jd"] - 2457000.0)
            frame_cd_inverse = np.asarray(row["cd_inverse"], dtype=float)
            ox, oy, _, _ = sky_offset_to_pixels(pos["ra_deg"], pos["dec_deg"], row["ra_pred"], row["dec_pred"], cd_inverse=frame_cd_inverse)
            # object pixel in padded canvas coordinates: anchor (requested-center pixel)
            # + sky offset + padding translation, minus the canvas geometric center so
            # moving_frame_stack aligns the object at the common center
            cx = (cube.shape[2] - 1) / 2.0
            cy = (cube.shape[1] - 1) / 2.0
            dx.append(row["anchor_x"] + ox + row["pad_x"] - cx)
            dy.append(row["anchor_y"] + oy + row["pad_y"] - cy)
        stacked = moving_frame_stack(clipped, inverse_variance, np.array(dx), np.array(dy), subpixel=True)
        target = centered_detection_score(stacked, subpixel_center=True)
        # production gate 1 (falsification-forged): per-frame flux consistency. A real
        # moving object keeps constant brightness across frames; a bright-star artifact
        # concentrates everything in one frame. top_flux_share = max single-frame
        # positive flux / total positive flux; artifacts approach 1.0, real objects
        # spread over the exposure count.
        frame_fluxes = []
        peak_dx = float(target.get("x") or 0.0)
        peak_dy = float(target.get("y") or 0.0)
        for i, row in enumerate(final_rows):
            # dx/dy are defined as object-pixel minus canvas center, so the object's
            # pixel in the padded canvas is dx + center; the detected peak can sit off
            # the exact center, and consistency must be measured at THE PEAK's pixels
            obj_x = dx[i] + (cube.shape[2] - 1) / 2.0 + peak_dx
            obj_y = dy[i] + (cube.shape[1] - 1) / 2.0 + peak_dy
            frame_fluxes.append(measure_frame_flux(arrays[i], obj_x, obj_y))
        positive = [f for f in frame_fluxes if f is not None and f > 0]
        n_measured = sum(1 for f in frame_fluxes if f is not None)
        total_pos = float(sum(positive))
        top_share = float(max(positive) / total_pos) if positive and total_pos > 0 else None
        n_significant = sum(1 for f in positive if f > 3.0)
        measured = [f for f in frame_fluxes if f is not None]
        median_sigma = float(np.median(measured)) if measured else None
        frac_significant = float(n_significant / n_measured) if n_measured else 0.0
        consistency = {
            # winsorized for reporting; raw values can explode when the aperture overlaps
            # a bright subtraction artifact, which is a weighting problem, not evidence
            "frame_fluxes_sigma": [None if f is None else round(min(float(f), 200.0), 2) for f in frame_fluxes],
            "frames_measured": n_measured,
            "frames_positive_gt3sigma": n_significant,
            "fraction_significant": round(frac_significant, 3),
            "median_flux_sigma": None if median_sigma is None else round(min(median_sigma, 200.0), 2),
            "top_flux_share": top_share,
            # gate forged by the injection test: the injected mover measured median +44
            # sigma with 11/11 frames significant; the falsified artifact measured median
            # ~0 with the entire stack z carried by one frame. Constant-brightness movers
            # are positive in most frames; contaminants concentrate in one.
            "consistent": bool(
                median_sigma is not None and median_sigma > 3.0
                and n_measured >= 5 and frac_significant >= 0.5
            ),
        }
        target["consistency"] = consistency
        control_max = 0.0
        control_scores = []
        for ctl in (controls[:12] if with_controls else []):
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

    # control floor is a property of the noise field, not of the trial: measure it once
    # on the central trial instead of redundantly per trial (13x saving)
    central = min(trials, key=lambda t: (abs(t["rho_au"] - center_rho), abs(t["dv_sigma"][0]) + abs(t["dv_sigma"][1])))
    floor_result = scan_trial(central)
    control_floor = floor_result["control_max_z"]
    print("control floor z (central trial):", round(control_floor, 2), flush=True)

    def target_only(trial):
        r = scan_trial(trial, with_controls=False)
        r["control_max_z"] = control_floor
        r["margin"] = float((r["target"].get("z") or 0.0) - control_floor)
        return r

    results = [target_only(t) if t is not central else floor_result for t in trials]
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
