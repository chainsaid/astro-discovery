"""Stage-1 driver: measure a production candidate's confirmation fan at real ZTF epochs.

Prototype for item 19 (ztf-scan-architecture). Uses field-009 rank-3 (cost_skipped
in TESS with 82 windows) as the reference case: if its fan at ZTF scale is small
enough for a handful of cutouts, the cross-archive economics are demonstrated on
a real candidate rather than the TNO-2 oracle.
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
    GeocentricEphemeris, ensure_discovery_wcs, fan_geometry_at_epoch, load_json,
)
from ztf_validate import query_ztf_metadata_tap  # noqa: E402

BASE = Path(__file__).parent
V2 = BASE / "mining-runs" / "ecliptic-multiepoch-pilot-v2"
EPHEMERIS_CACHE = BASE / "tess-ephemeris-cache"
OUT = BASE / "artifacts" / "ztf-confirmation-fan-field009-rank3.json"

CANDIDATE = {
    "field": "field-009",
    "batch": "followup-batch-s69",
    "rank": 3,
    "discovery_sector": 69,
}


def season_of(jd):
    # ZTF observing seasons roughly follow calendar years for ecliptic fields
    import astropy.time  # noqa: F401
    from astropy.time import Time
    return int(Time(float(jd), format="jd").to_datetime().year)


def main():
    started = time.time()
    cand_dir = V2 / "campaign" / CANDIDATE["field"] / CANDIDATE["batch"] / f"candidate-rank-{CANDIDATE['rank']}"
    plan = load_json(cand_dir / "moving-followup-response-plan.json")
    response = load_json(cand_dir / "tracklet-response.json")
    scan_path = V2 / "fields" / CANDIDATE["field"] / "scans" / f"s{CANDIDATE['discovery_sector']}" / f"matched-filter-scan-metrics-s{CANDIDATE['discovery_sector']}.json"
    scan_metrics = load_json(scan_path)
    detection = plan["detection"]
    rho_grid = [float(v) for v in plan["rho_grid_au"]]
    tangent_reference = {"ra_deg": float(scan_metrics["center_ra"]), "dec": float(scan_metrics["center_dec"])}
    tangent_reference = {"ra_deg": float(scan_metrics["center_ra"]), "dec_deg": float(scan_metrics["center_dec"])}

    scan_metrics["sector"] = CANDIDATE["discovery_sector"]
    discovery_wcs, fits_path = ensure_discovery_wcs(scan_metrics)
    print("discovery wcs acquired:", fits_path.name, flush=True)

    ref_btjd = float(scan_metrics["reference_epoch_btjd"])
    # ephemeris spanning discovery (2019-2020 era, btjd ~3200) through ZTF archive end (2024)
    tess_ephemeris = TessEphemeris.load_windows(
        [(ref_btjd + 2457000.0 - 15.0, 2460600.0)],
        cache_dir=EPHEMERIS_CACHE, step_hours=3.0, cache_only=False,
    )
    geo = GeocentricEphemeris()

    # propagate first without metadata: nominal mid-year epochs give fan centers,
    # then query a small box per season at the fan center (month-scale cone queries
    # time out server-side; small padded boxes are the reliable pattern).
    cache = BASE / "ztf-confirmation-metadata-cache"
    cache.mkdir(exist_ok=True)
    seasons = {}
    for year in range(2018, 2026):
        mid_btjd = (2459019.5 + 365.25 * (year - 2020) - 2457000.0)
        probe = fan_geometry_at_epoch(
            detection, scan_metrics, discovery_wcs, tess_ephemeris, geo,
            tangent_reference, mid_btjd, rho_grid[len(rho_grid) // 2: len(rho_grid) // 2 + 1],
        )
        if not probe or probe[0]["ra_deg"] is None:
            continue
        cra, cdec = probe[0]["ra_deg"], probe[0]["dec_deg"]
        jmin = mid_btjd + 2457000.0 - 200.0
        jmax = mid_btjd + 2457000.0 + 200.0
        try:
            rows = query_ztf_metadata_tap(
                cra, cdec, 0.3, jmin, jmax,
                cache / f"ztf-meta-field009-r3-{year}.csv",
            )
        except Exception as exc:
            print(year, "metadata query failed:", type(exc).__name__, flush=True)
            continue
        jds = sorted(float(r["obsjd"]) for r in rows)
        if len(jds) < 5:
            print(year, "only", len(jds), "exposures", flush=True)
            continue
        real_mid = float(np.mean(jds)) - 2457000.0
        points = fan_geometry_at_epoch(
            detection, scan_metrics, discovery_wcs, tess_ephemeris, geo,
            tangent_reference, real_mid, rho_grid,
        )
        xs = np.array([p["xi_deg"] for p in points]) * 3600.0
        ys = np.array([p["eta_deg"] for p in points]) * 3600.0
        span_x = float(xs.max() - xs.min()); span_y = float(ys.max() - ys.min())
        cx, cy = float(np.mean(xs)), float(np.mean(ys))
        radius = float(max(np.hypot(xs - cx, ys - cy)))
        seasons[str(year)] = {
            "exposures": len(jds),
            "jd_span": [float(min(jds)), float(max(jds))],
            "mid_epoch_btjd": real_mid,
            "elapsed_days_from_discovery": float(real_mid - ref_btjd),
            "fan_center_radec": [float(np.mean([p['ra_deg'] for p in points])), float(np.mean([p['dec_deg'] for p in points]))],
            "fan_span_arcsec": [span_x, span_y],
            "fan_radius_arcsec": radius,
            "prediction_points": points,
        }
        print(year, "exposures", len(jds), "span arcsec", round(span_x,1), round(span_y,1), "radius", round(radius,1), flush=True)

    artifact = {
        "schema": "ztf-confirmation-fan-v1",
        "candidate": CANDIDATE,
        "detection": detection,
        "rho_grid_au": rho_grid,
        "discovery_reference_epoch_btjd": ref_btjd,
        "observer_convention": "discovery inversion TESS spacecraft; propagation geocentric earth",
        "seasons": seasons,
        "runtime_seconds": time.time() - started,
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(artifact, indent=2, allow_nan=True))
    print("written", OUT, flush=True)


if __name__ == "__main__":
    main()
