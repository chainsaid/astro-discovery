"""Noise-chain control for pair-tolerant linking: link the REAL production
candidates of round-5 scan metrics (pure noise — no chains physically survived)
over epoch pairs, measure chain counts and chi2 distribution. This calibrates
the false-alarm background any pair-tolerant re-mining must overcome."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chain_false_alarm as cf  # noqa: E402
import link_epochs as le  # noqa: E402

BASE = Path(__file__).parent
CAMPAIGN = BASE / "mining-runs" / "round5-campaign-100deg2"


def epoch_row(field, sector):
    fdir = CAMPAIGN / f"{field}-run" / "fields" / field
    metrics_path = fdir / "scans" / f"s{sector}" / f"matched-filter-scan-metrics-s{sector}.json"
    metrics = json.loads(metrics_path.read_text())
    return {
        "label": f"s{sector}",
        "fits_path": str(fdir / "raw" / f"s{sector}.fits"),
        "reference_epoch_btjd": float(metrics["reference_epoch_btjd"]),
        "time_offset_range_days": metrics.get("time_offset_range_days", [-12.5, 12.5]),
        "production_candidates": [
            {**c, "z": c.get("z", c.get("calibrated_matched_filter_snr", 0.0))}
            for c in (metrics.get("post_selection_consistency_filtered_candidates") or [])
        ],
        "ephemeris_cache": str(BASE / "tess-ephemeris-cache"),
        "ephemeris_step_hours": metrics.get("ephemeris_step_hours", 3.0),
        "ephemeris_cache_only": False,
    }


def link_rows(rows):
    converted, crvals = [], []
    for row in rows:
        candidates, crval = cf.convert_candidates(row["fits_path"], row["production_candidates"], slope_offset=0.0)
        converted.append(candidates)
        crvals.append(crval)
    ra_ref = float(np.mean([row[0] for row in crvals]))
    dec_ref = float(np.mean([row[1] for row in crvals]))
    templates = [{
        "label": row["label"],
        "reference_epoch_btjd": row["reference_epoch_btjd"],
        "time_offset_range_days": row["time_offset_range_days"],
        "candidates": [],
    } for row in rows]
    east, north = le.tangent_basis(ra_ref, dec_ref)
    le.attach_observer_projection(
        templates, east, north, use_tess=True, cache_dir=rows[0]["ephemeris_cache"],
        step_hours=rows[0]["ephemeris_step_hours"], cache_only=False,
    )
    epochs = [{**t, "candidates": c} for t, c in zip(templates, converted)]
    le.add_tangent_coordinates(epochs, ra_ref, dec_ref)
    return le.link_candidates(epochs)


def main():
    field = sys.argv[1] if len(sys.argv) > 1 else "field-299"
    sectors = [int(s) for s in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["43", "70", "71"])]
    rows = {s: epoch_row(field, s) for s in sectors}
    out = {}
    pairs = [(a, b) for i, a in enumerate(sectors) for b in sectors[i + 1:]]
    for a, b in pairs:
        pair = [rows[a], rows[b]]
        ncand = [len(r["production_candidates"]) for r in pair]
        if 0 in ncand:
            out[f"s{a}_s{b}"] = {"candidate_counts": ncand, "chains": 0, "note": "empty epoch"}
            continue
        linked = link_rows(pair)
        chi2 = [float(c["chi2"]) for c in linked if c.get("chi2") is not None]
        physical = [c for c in linked if c.get("physical_distance")]
        entry = {
            "candidate_counts": ncand,
            "chains": len(linked),
            "physical_chains": len(physical),
            "chi2_min": min(chi2) if chi2 else None,
            "chi2_median": float(np.median(chi2)) if chi2 else None,
            "chi2_lt_10": sum(1 for c in chi2 if c < 10),
        }
        out[f"s{a}_s{b}"] = entry
        print(f"{field} s{a}_s{b}: {len(linked)} noise chains, {len(physical)} physical, chi2 min/med:",
              entry["chi2_min"], entry["chi2_median"], "chi2<10:", entry["chi2_lt_10"], flush=True)
    dest = BASE / "artifacts" / f"round6-noise-chain-control-{field}.json"
    dest.write_text(json.dumps(out, indent=1))
    print("written", dest.name, flush=True)


if __name__ == "__main__":
    main()
