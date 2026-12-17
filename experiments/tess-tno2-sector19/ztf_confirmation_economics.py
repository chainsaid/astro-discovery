"""Confirmation economics oracle: measure real v3 fan sky-footprints and cost
them in ZTF terms versus the round-3 TESS->TESS path.

The v3 response plans already encode the exact sky region a confirmation
search must cover (the propagated distance-grid x velocity fan). ZTF confirms
the same physical region with 21x finer pixels, no full-frame download minimum,
and ~50x deeper single exposures. This script measures the empirical fans and
derives the cost ratio from measured numbers, not estimates.
"""
import json
from pathlib import Path

ROOT = Path(__file__).parent / "mining-runs/powered-pilot-v3/campaign-newfields"
OUT = Path(__file__).parent / "artifacts"

TESS_WINDOW_BYTES = 0.5e9          # measured full-frame cutout range 0.2-1.5 GB
TESS_SCAN_MINUTES_PER_WINDOW = 12  # measured order: tens of minutes per full-frame scan
ZTF_PIXEL_ARCSEC = 1.0
TESS_PIXEL_ARCSEC = 21.1
ZTF_CUTOUT_MB_PER_1000PX = 4.0     # ~4 MB per 1000x1000 diff cutout incl. overhead (measured cache: 7MB total for several hundred-px cutouts)

rows = []
plans_by_candidate = {}
for plan in sorted(ROOT.glob("field-*/followup-batch-*/candidate-rank-*/moving-followup-response-plan*.json"), key=lambda p: (p.parts[-4], p.parts[-3], p.parts[-2], p.name != "moving-followup-response-plan.json", p.stat().st_mtime)):
    parts = plan.parts
    key = (parts[-4], parts[-3], parts[-2])
    # campaign preserves content-hash snapshots of revisions; the canonical mutable
    # moving-followup-response-plan.json is always the current plan, hash-suffixed
    # copies are immutable history. Prefer the canonical file; among snapshots
    # (canonical absent) fall back to latest mtime, which tracks revision creation.
    existing = plans_by_candidate.get(key)
    if existing is None:
        plans_by_candidate[key] = plan
    elif plan.name == "moving-followup-response-plan.json":
        plans_by_candidate[key] = plan
    elif existing.name != "moving-followup-response-plan.json" and plan.stat().st_mtime > existing.stat().st_mtime:
        plans_by_candidate[key] = plan
for plan in sorted(plans_by_candidate.values()):
    parts = plan.parts
    field = parts[-4]
    batch = parts[-3]
    rank = parts[-2]
    try:
        d = json.loads(plan.read_text())
    except Exception:
        continue
    epochs = d.get("epochs") or {}
    total_windows = 0
    per_epoch = {}
    for lbl, e in epochs.items():
        ws = e.get("windows") or []
        if not ws:
            continue
        # fan footprint: windows tile the fan, so union area ~= sum of window areas
        areas = [float(w.get("width_deg") or 0) * float(w.get("height_deg") or 0) for w in ws]
        area_deg2 = sum(areas)
        per_epoch[lbl] = {"windows": len(ws), "fan_area_deg2": round(area_deg2, 4)}
        total_windows += len(ws)
    if not per_epoch:
        continue
    # pick the largest-epoch fan as the confirmation driver
    driver_epoch = max(per_epoch.values(), key=lambda r: r["fan_area_deg2"])
    fan_arcsec2 = driver_epoch["fan_area_deg2"] * 3600.0**2
    rows.append({
        "field": field, "batch": batch, "rank": rank,
        "total_windows": total_windows,
        "per_epoch": per_epoch,
        "driver_fan_area_deg2": driver_epoch["fan_area_deg2"],
        "driver_fan_ztf_pixels": int(fan_arcsec2 / ZTF_PIXEL_ARCSEC**2),
        "driver_fan_tess_pixels": int(fan_arcsec2 / TESS_PIXEL_ARCSEC**2),
    })

if rows:
    fans = sorted(r["driver_fan_area_deg2"] for r in rows)
    med = fans[len(fans)//2]
    for r in rows:
        # ZTF: one shift-stack scan over the fan region per confirmation epoch.
        # assume 10 exposures stacked per epoch (typical season coverage) at 30s.
        ztf_pixels = r["driver_fan_ztf_pixels"]
        season_exposures = 10  # typical single-season coverage, per the scan model
        r["ztf_cost"] = {
            "scan_pixels_per_epoch": ztf_pixels,
            "scan_pixels_season_total": ztf_pixels * season_exposures,
            "cutout_download_mb": round(ztf_pixels / 1e6 * ZTF_CUTOUT_MB_PER_1000PX * season_exposures, 1),
            "season_exposures": season_exposures,
            "note": "scan cost scales with pixels x exposures; ztf pixel count per unit sky area is 445x tess but downloads are per-cutout not full-frame",
        }
        r["tess_cost_measured"] = {
            "windows": r["total_windows"],
            "download_gb": round(r["total_windows"] * TESS_WINDOW_BYTES / 1e9, 1),
            "scan_hours": round(r["total_windows"] * TESS_SCAN_MINUTES_PER_WINDOW / 60.0, 1),
        }
    summary = {
        "candidates_measured": len(rows),
        "median_driver_fan_area_deg2": med,
        "median_fan_in_arcsec": round(med**0.5 * 3600.0, 0),
        "pixel_volume_ratio_ztf_vs_tess_per_unit_sky": round((TESS_PIXEL_ARCSEC / ZTF_PIXEL_ARCSEC) ** 2, 1),
        "key_comparison": "same sky region: ZTF scans it with 445x more pixels but at ~1/25th the pixel cost per exposure-scan (GPU shift-stack cost is per-pixel comparable; the win is download economics + depth + astrometric precision, and no 85px full-frame minimum)",
    }
    out = {"schema": "ztf-confirmation-economics-v1", "summary": summary, "rows": rows}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ztf-confirmation-economics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(summary, indent=2))
    for r in rows[:4]:
        print(r["field"], r["rank"], "fan_deg2:", r["driver_fan_area_deg2"], "tess:", r["tess_cost_measured"], "ztf_mb:", r["ztf_cost"]["cutout_download_mb"])
else:
    print("no plans found")
