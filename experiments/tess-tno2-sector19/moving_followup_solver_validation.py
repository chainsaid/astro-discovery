"""Compare strict rank-revealing and fast normal-equation ePSF mosaic scans."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import blind_search  # noqa: E402
from moving_followup_execute import scan_execution_matches  # noqa: E402
from moving_followup_link import sha256_file  # noqa: E402
from moving_followup_mosaic import compact_write, validate_mosaic_scan_lineage  # noqa: E402

EXPERIMENT = Path(__file__).resolve().parent
FAST_ROOT = EXPERIMENT / "moving-followup-mosaic-execution"
STRICT_ROOT = EXPERIMENT / "moving-followup-mosaic-execution-strict"
SOURCE_MANIFEST = EXPERIMENT / "moving-followup-execution" / "moving-followup-execution-manifest.json"
FAST_INJECTION = EXPERIMENT / "moving-followup-mosaic-injection-validation.json"
STRICT_INJECTION = EXPERIMENT / "moving-followup-mosaic-injection-strict-validation.json"
OUT = EXPERIMENT / "moving-followup-mosaic-solver-validation.json"
EPOCHS = ("s59", "s73")


def load_json(path):
    return json.loads(Path(path).read_text())


def array_comparison(first, second, chunk_size=1_000_000):
    first = np.asarray(first)
    second = np.asarray(second)
    if first.shape != second.shape:
        raise ValueError(f"array shapes differ: {first.shape} versus {second.shape}")
    total_size = int(first.size)
    row_count = int(first.shape[0]) if first.ndim else 1
    row_size = int(np.prod(first.shape[1:])) if first.ndim > 1 else 1
    rows_per_chunk = max(1, int(chunk_size // max(row_size, 1)))
    exact_count = 0
    nan_mask_equal_count = 0
    diff_sum = 0.0
    max_diff = 0.0
    valid_count = 0
    for row_start in range(0, row_count, rows_per_chunk):
        row_stop = min(row_start + rows_per_chunk, row_count)
        a = np.asarray(first[row_start:row_stop], dtype=np.float64).reshape(-1)
        b = np.asarray(second[row_start:row_stop], dtype=np.float64).reshape(-1)
        a_nan = np.isnan(a)
        b_nan = np.isnan(b)
        both_nan = a_nan & b_nan
        exact_count += int(np.count_nonzero((a == b) | both_nan))
        nan_mask_equal_count += int(np.count_nonzero(a_nan == b_nan))
        valid = ~(a_nan | b_nan)
        if np.any(valid):
            diff = np.abs(a[valid] - b[valid])
            diff_sum += float(np.sum(diff))
            max_diff = max(max_diff, float(np.max(diff)))
            valid_count += int(diff.size)
    return {
        "shape": [int(x) for x in first.shape],
        "exact_or_both_nan_fraction": float(exact_count / total_size),
        "max_abs_diff": max_diff,
        "mean_abs_diff": float(diff_sum / valid_count) if valid_count else 0.0,
        "nan_mask_equal": bool(nan_mask_equal_count == total_size),
    }


def compare_mosaic_fits(fast_path, strict_path):
    with fits.open(fast_path, memmap=True) as fast, fits.open(strict_path, memmap=True) as strict:
        fast_flux = np.asarray(fast[1].data["FLUX"])
        strict_flux = np.asarray(strict[1].data["FLUX"])
        flux = array_comparison(fast_flux, strict_flux)
        fast_wcs = WCS(fast[2].header).celestial
        strict_wcs = WCS(strict[2].header).celestial
        wcs_max_abs_diff = float(max(
            np.max(np.abs(fast_wcs.wcs.crpix - strict_wcs.wcs.crpix)),
            np.max(np.abs(fast_wcs.wcs.crval - strict_wcs.wcs.crval)),
            np.max(np.abs(fast_wcs.pixel_scale_matrix - strict_wcs.pixel_scale_matrix)),
        ))
        return {
            "fast_fits_sha256": sha256_file(fast_path),
            "strict_fits_sha256": sha256_file(strict_path),
            "fits_bytes_equal": bool(sha256_file(fast_path) == sha256_file(strict_path)),
            "flux": flux,
            "time_equal": bool(np.array_equal(np.asarray(fast[1].data["TIME"]), np.asarray(strict[1].data["TIME"]))),
            "quality_equal": bool(np.array_equal(np.asarray(fast[1].data["QUALITY"]), np.asarray(strict[1].data["QUALITY"]))),
            "presence_equal": bool(np.array_equal(np.asarray(fast[2].data), np.asarray(strict[2].data))),
            "wcs_max_abs_diff": wcs_max_abs_diff,
            "pixel_content_equal": bool(
                flux["exact_or_both_nan_fraction"] == 1.0
                and flux["nan_mask_equal"]
                and np.array_equal(np.asarray(fast[1].data["TIME"]), np.asarray(strict[1].data["TIME"]))
                and np.array_equal(np.asarray(fast[1].data["QUALITY"]), np.asarray(strict[1].data["QUALITY"]))
                and np.array_equal(np.asarray(fast[2].data), np.asarray(strict[2].data))
                and wcs_max_abs_diff == 0.0
            ),
        }


def compare_residual_caches(fast_path, strict_path):
    with np.load(fast_path, allow_pickle=False) as fast, np.load(strict_path, allow_pickle=False) as strict:
        coefficients = array_comparison(fast["coefficients"], strict["coefficients"])
        residuals = array_comparison(fast["residuals"], strict["residuals"])
        fast_diagnostics = json.loads(fast["diagnostics"].item().decode())
        strict_diagnostics = json.loads(strict["diagnostics"].item().decode())
    median_abs_residual = float(fast_diagnostics["median_abs_residual_minus_static_median"])
    return {
        "fast_cache_sha256": sha256_file(fast_path),
        "strict_cache_sha256": sha256_file(strict_path),
        "coefficients": coefficients,
        "residuals": residuals,
        "fast_epsf_failures": fast_diagnostics["epsf_failures"],
        "strict_epsf_failures": strict_diagnostics["epsf_failures"],
        "median_abs_residual_minus_static_median": median_abs_residual,
        "max_residual_diff_over_median_abs_residual": float(residuals["max_abs_diff"] / median_abs_residual),
    }


def scan_row_by_epoch(manifest):
    return {row["epoch_label"]: row for row in manifest["scans"]}


def compare_scan_metrics(fast_metrics, strict_metrics):
    keys = (
        "post_selection_candidate_matched_calibrations",
        "post_selection_consistency_filtered_candidates",
    )
    equality = {key: fast_metrics.get(key) == strict_metrics.get(key) for key in keys}
    fast_candidates = fast_metrics["post_selection_candidate_matched_calibrations"]
    strict_candidates = strict_metrics["post_selection_candidate_matched_calibrations"]
    fast_top = fast_candidates[0] if fast_candidates else None
    strict_top = strict_candidates[0] if strict_candidates else None
    return {
        "fast_scan_metrics_sha256": sha256_file(fast_metrics["_path"]),
        "strict_scan_metrics_sha256": sha256_file(strict_metrics["_path"]),
        "candidate_lists_equal": bool(equality["post_selection_candidate_matched_calibrations"]),
        "consistency_filtered_lists_equal": bool(equality["post_selection_consistency_filtered_candidates"]),
        "top_candidate_equal": bool(fast_top == strict_top),
        "candidate_count": int(len(fast_metrics["post_selection_candidate_matched_calibrations"])),
        "fast_solver": fast_metrics.get("epsf_solver"),
        "strict_solver": strict_metrics.get("epsf_solver"),
    }


def load_metrics(path):
    metrics = load_json(path)
    metrics["_path"] = Path(path)
    return metrics


def validate_root_lineage(root, source_manifest_path, experiment_dir=EXPERIMENT):
    manifest_path = Path(root) / "moving-followup-mosaic-execution-manifest.json"
    manifest = load_json(manifest_path)
    experiment = Path(experiment_dir).resolve()
    for scan_row in manifest["scans"]:
        label = scan_row["epoch_label"]
        metrics_path = Path(scan_row["scan_metrics_path"])
        validate_mosaic_scan_lineage(
            scan_row, manifest["epochs"][label], metrics_path,
            source_manifest_path=source_manifest_path, mosaic_manifest=manifest,
        )
        workdir = metrics_path.resolve().parent.parent
        if not scan_execution_matches(
            workdir / "scan" / "scan-execution.json",
            experiment / "matched_filter_scan.py",
            scan_row["fits_sha256"],
            manifest.get("scan_args"),
            metrics_path,
        ):
            raise ValueError(f"scan execution sidecar does not match immutable scan inputs/settings: {metrics_path}")
    return manifest_path, manifest


def flux_summary(artifact, flux=1.5):
    key = f"{float(flux):g}"
    return artifact["flux_summary"][key]


def validate_injection_identity(fast, strict):
    """Reject solver comparisons that do not bind the same injected population."""
    mismatches = []
    for key in ("seed", "trials", "position_sigma_px", "velocity_sigma_px_day"):
        if fast.get(key) != strict.get(key):
            mismatches.append(f"population {key}: {fast.get(key)!r} versus {strict.get(key)!r}")
    for key in ("plan_sha256", "source_manifest_sha256", "discovery_scan_sha256"):
        fast_value = (fast.get("inputs") or {}).get(key)
        strict_value = (strict.get("inputs") or {}).get(key)
        if fast_value != strict_value:
            mismatches.append(f"input {key}: {fast_value!r} versus {strict_value!r}")
    if mismatches:
        raise ValueError("injection artifacts do not describe the same run inputs: " + "; ".join(mismatches))


def validate_injection_execution_binding(artifact, manifest_path, label):
    expected = sha256_file(manifest_path)
    actual = (artifact.get("inputs") or {}).get("manifest_sha256")
    if actual != expected:
        raise ValueError(
            f"{label} injection artifact is not bound to the supplied {label} mosaic execution manifest: "
            f"{actual!r} versus {expected!r}"
        )


def validate_trial_identity(fast_trials, strict_trials):
    mismatches = []
    for trial_index in sorted(set(fast_trials) & set(strict_trials)):
        fast_trial = fast_trials[trial_index]
        strict_trial = strict_trials[trial_index]
        for key in ("distance_au", "discovery_injection"):
            if fast_trial.get(key) != strict_trial.get(key):
                mismatches.append(int(trial_index))
                break
    if mismatches:
        raise ValueError(f"injection artifacts pair different physical trials at indices: {mismatches}")


def compare_injection_artifacts(fast_path, strict_path, flux=1.5):
    fast = load_json(fast_path)
    strict = load_json(strict_path)
    validate_injection_identity(fast, strict)
    fast_summary = flux_summary(fast, flux)
    strict_summary = flux_summary(strict, flux)
    fast_entry = next(row for row in fast["fluxes"] if float(row["flux"]) == float(flux))
    strict_entry = next(row for row in strict["fluxes"] if float(row["flux"]) == float(flux))
    fast_trials = {row["trial_index"]: row for row in fast_entry["trials"]}
    strict_trials = {row["trial_index"]: row for row in strict_entry["trials"]}
    validate_trial_identity(fast_trials, strict_trials)
    fast_trial_indices = set(fast_trials)
    strict_trial_indices = set(strict_trials)
    common = sorted(fast_trial_indices & strict_trial_indices)
    recovery_differences = []
    failure_stage_differences = []
    detection_status_differences = 0
    selection_loss_differences = 0
    correct_snr_differences = []
    for trial_index in common:
        fast_trial = fast_trials[trial_index]
        strict_trial = strict_trials[trial_index]
        if bool(fast_trial.get("end_to_end_recovered")) != bool(strict_trial.get("end_to_end_recovered")):
            recovery_differences.append(int(trial_index))
        if fast_trial.get("failure_stage") != strict_trial.get("failure_stage"):
            failure_stage_differences.append(int(trial_index))
        fast_windows = set(fast_trial.get("window_scan_diagnostics", {}))
        strict_windows = set(strict_trial.get("window_scan_diagnostics", {}))
        if fast_windows != strict_windows:
            detection_status_differences += 1
        for window in sorted(fast_windows & strict_windows):
            fast_diagnostic = fast_trial["window_scan_diagnostics"][window]
            strict_diagnostic = strict_trial["window_scan_diagnostics"][window]
            for key in ("detected_in_scan", "detected_in_production_candidates"):
                if bool(fast_diagnostic.get(key)) != bool(strict_diagnostic.get(key)):
                    detection_status_differences += 1
            fast_loss = ((fast_diagnostic.get("correct_path") or {}).get("scan_selection") or {}).get("selection_loss")
            strict_loss = ((strict_diagnostic.get("correct_path") or {}).get("scan_selection") or {}).get("selection_loss")
            if fast_loss != strict_loss:
                selection_loss_differences += 1
            fast_snr = (fast_diagnostic.get("correct_path") or {}).get("raw_matched_filter_snr")
            strict_snr = (strict_diagnostic.get("correct_path") or {}).get("raw_matched_filter_snr")
            if fast_snr is not None and strict_snr is not None:
                correct_snr_differences.append(abs(float(fast_snr) - float(strict_snr)))
    scalar_keys = (
        "count", "geometrically_covered", "single_window_covered", "geometrically_possible",
        "discovery_detected", "discovery_position_detected", "conditional_link_recovered",
        "end_to_end_recovered", "end_to_end_position_recovered", "recovered",
    )
    return {
        "flux": float(flux),
        "fast_artifact_sha256": sha256_file(fast_path),
        "strict_artifact_sha256": sha256_file(strict_path),
        "scalar_summary_equal": {key: fast_summary.get(key) == strict_summary.get(key) for key in scalar_keys},
        "failure_stage_counts_equal": fast_summary.get("failure_stage_counts") == strict_summary.get("failure_stage_counts"),
        "correct_path_scan_decomposition_equal": fast_summary.get("correct_path_scan_decomposition") == strict_summary.get("correct_path_scan_decomposition"),
        "fast_end_to_end_recovered": int(fast_summary["end_to_end_recovered"]),
        "strict_end_to_end_recovered": int(strict_summary["end_to_end_recovered"]),
        "trial_index_sets_equal": fast_trial_indices == strict_trial_indices,
        "fast_only_trials": sorted(fast_trial_indices - strict_trial_indices),
        "strict_only_trials": sorted(strict_trial_indices - fast_trial_indices),
        "trial_recovery_differences": recovery_differences,
        "trial_failure_stage_differences": failure_stage_differences,
        "window_detection_status_differences": int(detection_status_differences),
        "window_selection_loss_differences": int(selection_loss_differences),
        "max_correct_path_snr_abs_diff": float(max(correct_snr_differences, default=0.0)),
        "mean_correct_path_snr_abs_diff": float(np.mean(correct_snr_differences)) if correct_snr_differences else 0.0,
    }


def validate_solver_comparison(fast_root=FAST_ROOT, strict_root=STRICT_ROOT, source_manifest_path=SOURCE_MANIFEST,
                               fast_injection_path=FAST_INJECTION, strict_injection_path=STRICT_INJECTION,
                               out_path=OUT, experiment_dir=EXPERIMENT):
    fast_root = Path(fast_root)
    strict_root = Path(strict_root)
    fast_manifest_path, fast_manifest = validate_root_lineage(fast_root, source_manifest_path, experiment_dir=experiment_dir)
    strict_manifest_path, strict_manifest = validate_root_lineage(strict_root, source_manifest_path, experiment_dir=experiment_dir)
    fast_scans = scan_row_by_epoch(fast_manifest)
    strict_scans = scan_row_by_epoch(strict_manifest)
    epochs = {}
    for label in EPOCHS:
        fast_workdir = Path(fast_scans[label]["scan_metrics_path"]).resolve().parent.parent
        strict_workdir = Path(strict_scans[label]["scan_metrics_path"]).resolve().parent.parent
        mosaic = compare_mosaic_fits(fast_workdir / "mosaic-binned.fits", strict_workdir / "mosaic-binned.fits")
        cache = compare_residual_caches(fast_workdir / "gaia-residual-cache.npz", strict_workdir / "gaia-residual-cache.npz")
        scan = compare_scan_metrics(
            load_metrics(fast_scans[label]["scan_metrics_path"]),
            load_metrics(strict_scans[label]["scan_metrics_path"]),
        )
        epochs[label] = {
            "mosaic": mosaic,
            "cache": cache,
            "scan": scan,
        }
    fast_injection = load_json(fast_injection_path)
    strict_injection = load_json(strict_injection_path)
    validate_injection_execution_binding(fast_injection, fast_manifest_path, "fast")
    validate_injection_execution_binding(strict_injection, strict_manifest_path, "strict")
    injection = compare_injection_artifacts(fast_injection_path, strict_injection_path)
    payload = blind_search.json_ready({
        "schema": "astro-moving-followup-mosaic-solver-validation-v1",
        "generated_by": "experiments/tess-tno2-sector19/moving_followup_solver_validation.py",
        "inputs": {
            "fast_manifest_sha256": sha256_file(fast_manifest_path),
            "strict_manifest_sha256": sha256_file(strict_manifest_path),
            "source_manifest_sha256": sha256_file(source_manifest_path),
        },
        "execution": {
            "fast_scan_args": fast_manifest.get("scan_args"),
            "strict_scan_args": strict_manifest.get("scan_args"),
            "fast_bin_hours": fast_manifest.get("bin_hours"),
            "strict_bin_hours": strict_manifest.get("bin_hours"),
        },
        "epochs": epochs,
        "injection": {
            **injection,
            "execution_manifest_binding_validated": True,
            "population_identity_validated": True,
        },
        "summary": {
            "all_mosaic_pixel_content_equal": all(row["mosaic"]["pixel_content_equal"] for row in epochs.values()),
            "all_scan_candidate_lists_equal": all(row["scan"]["candidate_lists_equal"] for row in epochs.values()),
            "all_consistency_filtered_lists_equal": all(row["scan"]["consistency_filtered_lists_equal"] for row in epochs.values()),
            "max_residual_diff_over_median_abs_residual": float(max(
                row["cache"]["max_residual_diff_over_median_abs_residual"] for row in epochs.values()
            )),
            "strict_injection_end_to_end_equals_fast": injection["fast_end_to_end_recovered"] == injection["strict_end_to_end_recovered"],
            "strict_injection_recovery_mask_equal": not injection["trial_recovery_differences"],
        },
        "limitations": [
            "this comparison covers the two TNO-2 regression mosaics and their confused backgrounds, not every conceivable ePSF conditioning case",
            "the direct strict/fast injection comparison is measured at flux 1.5, the regime where mosaic followup-scan sensitivity is the active bottleneck",
            "independently stitched mosaic FITS bytes differ in checksum/NaN bit-level encodings even though pixel, time, quality, presence, and WCS content compare exactly",
            "the fast normal-equations solver remains an explicit triage solver; this result removes it as the explanation for the measured regression-mosaic sensitivity floor but does not make it a universal strict-solver replacement",
        ],
    })
    compact_write(payload, out_path)
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast-root", type=Path, default=FAST_ROOT)
    parser.add_argument("--strict-root", type=Path, default=STRICT_ROOT)
    parser.add_argument("--source-manifest", type=Path, default=SOURCE_MANIFEST)
    parser.add_argument("--fast-injection", type=Path, default=FAST_INJECTION)
    parser.add_argument("--strict-injection", type=Path, default=STRICT_INJECTION)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--experiment-dir", type=Path, default=EXPERIMENT)
    args = parser.parse_args(argv)
    payload = validate_solver_comparison(
        fast_root=args.fast_root,
        strict_root=args.strict_root,
        source_manifest_path=args.source_manifest,
        fast_injection_path=args.fast_injection,
        strict_injection_path=args.strict_injection,
        out_path=args.out,
        experiment_dir=args.experiment_dir,
    )
    print(json.dumps(payload["summary"], sort_keys=True))


if __name__ == "__main__":
    main()
