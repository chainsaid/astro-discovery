"""Cross-epoch validation of production consistency-filtered matched-filter candidates."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
from astropy.io import fits

import chain_false_alarm as cf
import link_epochs as le
from blind_search import json_ready

SCAN_SCHEMA = "tno2-matched-filter-scan-v2-truthfree"
CHAIN_SCHEMA = "tno2-production-chain-validation-v2-truthfree"


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def circular_mean_ra_deg(values):
    values = np.asarray(values, dtype=float)
    if float(np.max(values) - np.min(values)) <= 180.0:
        return float(np.mean(values))
    angles = np.radians(values)
    mean = np.degrees(np.arctan2(np.mean(np.sin(angles)), np.mean(np.cos(angles))))
    return float(mean % 360.0)



def validate_scan_fits_identity(metrics, fits_path, metrics_path):
    expected = metrics.get("fits_sha256")
    if not isinstance(expected, str) or len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise ValueError(f"{metrics_path}: scan metrics lack a valid fits_sha256; regenerate the scan")
    actual = file_sha256(fits_path)
    if actual != expected:
        raise ValueError(
            f"{metrics_path}: scan metrics were produced for FITS sha256 {expected}, "
            f"but {fits_path} has sha256 {actual}"
        )
    return actual


def observation_window(fits_path):
    """Use the raw cutout's corrected TESS cadence times, not its configured label."""
    with fits.open(fits_path) as hdul:
        primary, pixels = hdul[0].header, hdul[1]
        def header(key, default=None):
            return pixels.header.get(key, primary.get(key, default))

        sector = int(header("SECTOR", 0))
        if sector < 1 or header("BJDREFI") != 2457000 or header("BJDREFF", 0) != 0 or header("TIMESYS") != "TDB":
            raise ValueError(f"{fits_path}: expected a sector and TESS BTJD/TDB cadence metadata")
        times = np.asarray(pixels.data["TIME"], dtype=float)
        if "TIMECORR" in pixels.columns.names:
            times = times - np.asarray(pixels.data["TIMECORR"], dtype=float)
        times = times[np.isfinite(times)]
        if times.size < 2 or times.min() == times.max():
            raise ValueError(f"{fits_path}: fewer than two distinct finite cadences")
        return {"sector": sector, "start_btjd": float(times.min()), "end_btjd": float(times.max())}


def validate_epoch_isolation(prepared):
    seen_labels, seen_fits, seen_scans = set(), set(), set()
    for epoch in prepared:
        label, source = epoch["label"], epoch["epoch_input"]
        if label in seen_labels:
            raise ValueError(f"duplicate epoch label {label}")
        if source["fits_sha256"] in seen_fits or source["scan_metrics_sha256"] in seen_scans:
            raise ValueError(f"epoch {label} reuses an earlier epoch's FITS or scan metrics")
        seen_labels.add(label)
        seen_fits.add(source["fits_sha256"])
        seen_scans.add(source["scan_metrics_sha256"])
    previous = None
    for epoch in sorted(prepared, key=lambda item: item["epoch_input"]["start_btjd"]):
        if previous and epoch["epoch_input"]["start_btjd"] <= previous["epoch_input"]["end_btjd"]:
            raise ValueError(f"observation windows overlap: {previous['label']} and {epoch['label']}")
        previous = epoch




def production_consistency_candidates(metrics):
    rows = []
    for row in metrics.get("post_selection_candidate_matched_calibrations", []):
        if not row.get("paper_consistency", {}).get("passed"):
            continue
        fixed = row.get("fixed_trial") or {}
        rows.append({
            "rank": int(row["rank"]),
            "x": int(row["x"]),
            "y": int(row["y"]),
            "vx": float(row["vx"]),
            "vy": float(row["vy"]),
            "z": float(fixed["calibrated_matched_filter_snr"]),
        })
    return rows


def prepare_production_epoch(label, fits_path, metrics_path, expected_sector=None):
    scan_bytes = Path(metrics_path).read_bytes()
    metrics = json.loads(scan_bytes)
    if metrics.get("schema") != SCAN_SCHEMA:
        raise ValueError(f"{metrics_path}: production linking requires truth-free scan metrics")
    fits_hash = validate_scan_fits_identity(metrics, fits_path, metrics_path)
    observation = observation_window(fits_path)
    if metrics.get("sector") != observation["sector"] or (
        expected_sector is not None and expected_sector != observation["sector"]
    ):
        raise ValueError(f"epoch {label}: configured, scan and FITS sectors do not agree")
    reference_epoch = float(metrics["reference_epoch_btjd"])
    if not observation["start_btjd"] <= reference_epoch <= observation["end_btjd"]:
        raise ValueError(f"epoch {label}: scan reference time is outside the FITS observation window")
    candidates = production_consistency_candidates(metrics)
    converted, crval = cf.convert_candidates(fits_path, candidates, slope_offset=0.0)
    return {
        "label": label,
        "metrics": metrics,
        "reference_epoch_btjd": reference_epoch,
        "epoch_input": {
            **observation, "fits_sha256": fits_hash,
            "scan_metrics_sha256": hashlib.sha256(scan_bytes).hexdigest(),
        },
        "time_offset_range_days": metrics.get("time_offset_range_days", [-12.5, 12.5]),
        "crval": crval,
        "candidates": converted,
        "candidate_count": len(converted),
    }


def link_production_epochs(prepared, use_tess=True, ephemeris_cache="tess-ephemeris-cache", ephemeris_step_hours=3.0, ephemeris_cache_only=False, position_sigma_deg=0.003, velocity_sigma_deg_day=0.0002):
    validate_epoch_isolation(prepared)
    ra_ref = circular_mean_ra_deg([item["crval"][0] for item in prepared])
    dec_ref = float(np.mean([item["crval"][1] for item in prepared]))
    templates = [{
        "label": item["label"],
        "reference_epoch_btjd": item["reference_epoch_btjd"],
        "time_offset_range_days": item["time_offset_range_days"],
        "candidates": [],
    } for item in prepared]
    east, north = le.tangent_basis(ra_ref, dec_ref)
    le.attach_observer_projection(
        templates, east, north,
        use_tess=use_tess,
        cache_dir=ephemeris_cache,
        step_hours=ephemeris_step_hours,
        cache_only=ephemeris_cache_only,
    )
    epochs = [
        {**template, "candidates": item["candidates"]}
        for item, template in zip(prepared, templates)
    ]
    le.add_tangent_coordinates(epochs, ra_ref, dec_ref)
    linked = le.link_candidates(
        epochs,
        position_sigma_deg=position_sigma_deg,
        velocity_sigma_deg_day=velocity_sigma_deg_day,
    )
    return linked, {"ra_deg": ra_ref, "dec_deg": dec_ref}


def annotate_benchmark(linked, truth_scores):
    truth = {
        label: score.get("benchmark_quadratic_truth")
        for label, score in truth_scores.items()
    }
    for row in linked:
        errors = {}
        for label, benchmark in truth.items():
            if benchmark is None:
                errors[label] = None
                continue
            position = row["epoch_positions"][label]
            errors[label] = float(np.hypot(position["x"] - benchmark["x"], position["y"] - benchmark["y"]))
        row["post_selection_position_errors_px"] = errors
    return linked


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epoch", nargs=3, action="append", required=True, metavar=("LABEL", "FITS", "MATCHED_METRICS"))
    parser.add_argument("--expected-sector", nargs=2, action="append", default=[], metavar=("LABEL", "SECTOR"))
    parser.add_argument("--out", type=Path, default=Path("production-chain-validation-metrics.json"))
    parser.add_argument("--position-sigma-deg", type=float, default=0.003)
    parser.add_argument("--velocity-sigma-deg-day", type=float, default=0.0002)
    parser.add_argument("--ephemeris-cache", type=Path, default=Path("tess-ephemeris-cache"))
    parser.add_argument("--ephemeris-step-hours", type=float, default=3.0)
    parser.add_argument("--ephemeris-cache-only", action="store_true")
    parser.add_argument("--earth-center-observer", action="store_true")
    parser.add_argument("--truth-score", nargs=2, action="append", default=[], metavar=("LABEL", "SCORE_JSON"))
    parser.add_argument("--benchmark-diagnostics-out", type=Path, default=None)
    parser.add_argument("--max-output-chains", type=int, default=10)
    args = parser.parse_args()
    if len(args.epoch) < 2:
        parser.error("production chain validation requires at least two epochs")

    expected_sectors = {label: int(sector) for label, sector in args.expected_sector}
    if len(expected_sectors) != len(args.expected_sector) or set(expected_sectors) - {item[0] for item in args.epoch}:
        parser.error("--expected-sector must name a unique configured epoch")
    prepared = [
        prepare_production_epoch(label, fits_path, metrics_path, expected_sector=expected_sectors.get(label))
        for label, fits_path, metrics_path in args.epoch
    ]
    linked, tangent_reference = link_production_epochs(
        prepared,
        use_tess=not args.earth_center_observer,
        ephemeris_cache=args.ephemeris_cache,
        ephemeris_step_hours=args.ephemeris_step_hours,
        ephemeris_cache_only=args.ephemeris_cache_only,
        position_sigma_deg=args.position_sigma_deg,
        velocity_sigma_deg_day=args.velocity_sigma_deg_day,
    )
    truth_scores = {
        label: json.loads(Path(path).read_text(encoding="utf-8"))
        for label, path in args.truth_score
    }
    physical = [row for row in linked if row["physical_distance"]]
    top = physical[0] if physical else None
    result = json_ready({
        "schema": CHAIN_SCHEMA,
        "mode": "production consistency-filtered matched-filter cross-epoch chain validation; benchmark truth is absent from this production artifact",
        "candidate_selection": "raw-scan clustered candidates passing Han-style calibrated-S/N and segment-consistency cuts",
        "candidate_counts": {item["label"]: item["candidate_count"] for item in prepared},
        "epoch_inputs": {item["label"]: item["epoch_input"] for item in prepared},
        "chain_count": int(len(linked)),
        "physical_chain_count": int(len(physical)),
        "tangent_reference": tangent_reference,
        "sigmas": {
            "position_deg": float(args.position_sigma_deg),
            "velocity_deg_day": float(args.velocity_sigma_deg_day),
        },
        "top_physical_chain": top,
        "next_physical_chi2": physical[1]["chi2"] if len(physical) > 1 else None,
        "physical_chi2_separation": (physical[1]["chi2"] - physical[0]["chi2"]) if len(physical) > 1 else None,
        "top_physical_chains": physical[:args.max_output_chains],
        "caveats": [
            "The chain is built only from candidates passing the production single-sector consistency filter.",
            "Benchmark truth is scored in separate diagnostic artifacts and is not used to rank or select the chain.",
        ],
    })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    if args.benchmark_diagnostics_out is not None:
        if len(truth_scores) < len(prepared):
            raise ValueError("benchmark diagnostics require a truth score for every production epoch")
        diagnostic_linked = annotate_benchmark(copy.deepcopy(linked), truth_scores)
        diagnostic_physical = [row for row in diagnostic_linked if row["physical_distance"]]
        diagnostic = {
            **copy.deepcopy(result),
            "schema": "tno2-production-chain-benchmark-diagnostics-v1",
            "mode": "post-selection benchmark diagnostics for production chain validation; never used for selection",
            "top_physical_chain": diagnostic_physical[0] if diagnostic_physical else None,
            "top_physical_chains": diagnostic_physical[:args.max_output_chains],
            "truth_score_files": {label: str(path) for label, path in args.truth_score},
        }
        args.benchmark_diagnostics_out.write_text(
            json.dumps(json_ready(diagnostic), separators=(",", ":"), allow_nan=False) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(json_ready({
        "candidate_counts": result["candidate_counts"],
        "physical_chain_count": result["physical_chain_count"],
        "top_chi2": None if top is None else top["chi2"],
        "next_physical_chi2": result["next_physical_chi2"],
        "top_epoch_ranks": None if top is None else top["epoch_ranks"],
    }), separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
