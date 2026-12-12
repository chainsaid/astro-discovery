"""Post-selection benchmark scoring for production matched-filter scan artifacts.

The production scan writes scan-only metrics.  This separate diagnostic entry
point recomputes benchmark truth from the TESS ephemeris and compares it with
already frozen scan candidates; it never feeds candidate selection or chaining.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from astropy.wcs import WCS

import blind_search
from blind_curve_search import fitted_truth_quadratic_track
from gaia_starfield import load_tess_cutout
from tess_ephemeris import TessEphemeris


def load_scan_truth_inputs(fits_path, metrics_path, gaia_cache=None, residual_cache=None,
                           ephemeris_cache=None, ephemeris_step_hours=3.0, ephemeris_cache_only=False):
    metrics_path = Path(metrics_path)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if gaia_cache is None:
        gaia_cache = metrics_path.parent / "gaia-dr3-cache.ecsv"
    if residual_cache is None:
        residual_cache = metrics_path.parent / "gaia-residual-cache.npz"
    # Truth scoring needs only the binned timestamps and WCS, not another
    # Gaia subtraction.  Reconstruct the production quality selection from the
    # rejection indices frozen in the scan artifact so this diagnostic cannot
    # depend on mutable local residual-cache state.
    _, time, wcs, _ = load_tess_cutout(Path(fits_path), bin_hours=metrics.get("bin_hours", 3.0))
    use_bins = np.ones(len(time), dtype=bool)
    rejection = metrics.get("scattered_light_rejection", {})
    for index in metrics.get("nonfinite_rejected_bin_indices", []):
        use_bins[int(index)] = False
    for index in rejection.get("rejected_bin_indices", []):
        use_bins[int(index)] = False
    if int(metrics.get("input_bins", len(time))) != len(time):
        raise ValueError("scan metrics input_bins do not match the FITS time axis")
    tm = time[use_bins]
    if len(tm) != int(metrics.get("retained_bins", len(tm))):
        raise ValueError("scan metrics retained_bins do not match the recorded rejection indices")
    reference_epoch = float(metrics["reference_epoch_btjd"])
    reference_jd = reference_epoch + 2457000.0
    half_span = float(np.max(np.abs(tm - reference_epoch)) + 1.0)
    ephemeris = TessEphemeris.load(
        reference_jd - half_span,
        reference_jd + half_span,
        cache_dir=ephemeris_cache or (Path(__file__).resolve().parent / "tess-ephemeris-cache"),
        step_hours=ephemeris_step_hours,
        cache_only=ephemeris_cache_only,
    )
    observer_positions = np.array([
        ephemeris.position_equatorial(float(t) + 2457000.0)
        for t in tm
    ])
    return metrics, tm, wcs, reference_epoch, observer_positions


def score_scan_metrics(metrics, tm, wcs, reference_epoch, observer_positions):
    truth = fitted_truth_quadratic_track(
        tm, wcs, reference_epoch, observer_positions=observer_positions
    )
    return {
        "benchmark_quadratic_truth": truth,
        "candidate_matches": blind_search.match_truth(
            metrics.get("forward_time", {}).get("clustered_candidates", []), truth
        ),
        "two_stage_matches": blind_search.match_truth(
            metrics.get("two_stage_normalized_scan", {}).get("clustered_candidates", []), truth
        ) if metrics.get("two_stage_normalized_scan") is not None else [],
    }


def score_from_files(fits_path, metrics_path, gaia_cache=None, residual_cache=None,
                     ephemeris_cache=None, ephemeris_step_hours=3.0, ephemeris_cache_only=False):
    metrics, tm, wcs, reference_epoch, observer_positions = load_scan_truth_inputs(
        fits_path, metrics_path,
        gaia_cache=gaia_cache,
        residual_cache=residual_cache,
        ephemeris_cache=ephemeris_cache,
        ephemeris_step_hours=ephemeris_step_hours,
        ephemeris_cache_only=ephemeris_cache_only,
    )
    scored = score_scan_metrics(metrics, tm, wcs, reference_epoch, observer_positions)
    return blind_search.json_ready({
        "schema": "tno2-scan-truth-score-v1",
        "mode": "post-selection benchmark truth scoring only; not used for production scan or chain selection",
        "scan_metrics": str(metrics_path),
        "reference_epoch_btjd": reference_epoch,
        **scored,
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epoch", nargs=3, action="append", required=True,
                        metavar=("LABEL", "FITS", "SCAN_METRICS"))
    parser.add_argument("--out-dir", type=Path, default=Path("."))
    parser.add_argument("--gaia-cache", type=Path, default=None)
    parser.add_argument("--residual-cache", type=Path, default=None)
    parser.add_argument("--ephemeris-cache", type=Path, default=None)
    parser.add_argument("--ephemeris-step-hours", type=float, default=3.0)
    parser.add_argument("--ephemeris-cache-only", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for label, fits_path, metrics_path in args.epoch:
        result = score_from_files(
            Path(fits_path), Path(metrics_path),
            gaia_cache=args.gaia_cache,
            residual_cache=args.residual_cache,
            ephemeris_cache=args.ephemeris_cache,
            ephemeris_step_hours=args.ephemeris_step_hours,
            ephemeris_cache_only=args.ephemeris_cache_only,
        )
        result["epoch"] = label
        out = args.out_dir / f"scan-truth-score-{label}.json"
        out.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
        best = min(result["two_stage_matches"] or result["candidate_matches"], key=lambda row: row["position_error_px"], default=None)
        outputs.append({"epoch": label, "out": str(out), "best_match": best})
    print(json.dumps({"outputs": outputs}, separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
