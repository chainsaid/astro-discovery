"""Batch per-candidate closed-loop followup orchestration with explicit outcomes."""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import blind_search  # noqa: E402
from moving_followup_closed_loop import (  # noqa: E402
    DEFAULT_SCAN_ARGS,
    DISCOVERY_FITS,
    DISCOVERY_GAIA_CACHE,
    DISCOVERY_RESIDUAL_CACHE,
    DISCOVERY_SCAN,
    EPHEMERIS_CACHE,
    default_target_epochs,
    content_addressed_copy,
    parse_target_epoch_spec,
    run_closed_loop,
)
from gaia_starfield import sha256_file  # noqa: E402
from moving_followup_execute import PlannedWindowCoverageError  # noqa: E402
from moving_followup_mosaic import compact_write  # noqa: E402
from moving_followup_mosaic_execute import MosaicGpuMemoryExceeded  # noqa: E402
from moving_followup_scan_reuse import (  # noqa: E402
    evaluate_preexisting_scan_link,
    infer_response_rho_grid,
    parse_target_scan_spec,
    scan_derived_target_epochs,
)

EXPERIMENT = Path(__file__).resolve().parent
DEFAULT_BATCH_OUTPUT_ROOT = EXPERIMENT / "moving-followup-candidate-batch"
BATCH_DEFAULT_SCAN_ARGS = [*DEFAULT_SCAN_ARGS, "--oriented-velocity-grid"]


def production_candidate_ranks(scan_metrics):
    rows = scan_metrics.get("post_selection_consistency_filtered_candidates") or []
    return sorted({int(row["rank"]) for row in rows if int(row.get("rank", 0)) > 0})


def select_candidate_ranks(scan_metrics, requested=None, max_candidates=None):
    available = production_candidate_ranks(scan_metrics)
    if requested:
        missing = sorted(set(map(int, requested)) - set(available))
        if missing:
            raise ValueError(f"consistency-filtered candidate rank(s) unavailable: {missing}")
        ranks = list(dict.fromkeys(map(int, requested)))
    else:
        ranks = available
    if max_candidates is not None:
        ranks = ranks[:int(max_candidates)]
    return ranks


def portable_path(path):
    path = Path(path).resolve()
    try:
        return str(path.relative_to(EXPERIMENT))
    except ValueError:
        return str(path)


def outcome_from_payload(payload, validation_path):
    selected = payload.get("selected_chain")
    execution = payload.get("execution") or {}
    chain_status = payload["chain_outcome"]["status"]
    quality = payload.get("chain_quality") or {}
    status = chain_status
    if chain_status == "linked" and quality:
        status = "linked_reviewable_lead" if quality.get("triage_status") == "reviewable_lead" else "linked_unconfirmed_or_rejected"
    return {
        "candidate_rank": int(payload["inputs"]["candidate_rank"]),
        "status": status,
        "chain_status": chain_status,
        "reason": payload["chain_outcome"].get("reason"),
        "score": None if selected is None else selected.get("score"),
        "distance_au": None if selected is None else selected.get("distance_au"),
        "nearest_alternative_chain_score_ratio": (
            None if selected is None else selected.get("nearest_alternative_chain_score_ratio")
        ),
        "chain_triage_status": None if payload.get("chain_quality") is None else payload["chain_quality"].get("triage_status"),
        "chain_quality_flags": [] if payload.get("chain_quality") is None else payload["chain_quality"].get("flags"),
        "coverage_missing_windows": execution.get("coverage_missing_windows"),
        "window_count": (execution.get("acquisition_cost") or {}).get("window_count"),
        "requested_pixels_per_cadence": (execution.get("acquisition_cost") or {}).get("requested_pixels_per_cadence"),
        "acquisition_cache_hit": execution.get("acquisition_cache_hit"),
        "mosaic_cache_hit": execution.get("mosaic_cache_hit"),
        "validation_path": portable_path(validation_path),
    }


def internal_error_outcome(candidate_rank, exc):
    return {
        "candidate_rank": int(candidate_rank),
        "status": "internal_error",
        "chain_status": None,
        "reason": f"{type(exc).__name__}: {exc}",
        "score": None,
        "distance_au": None,
        "nearest_alternative_chain_score_ratio": None,
        "chain_triage_status": None,
        "chain_quality_flags": [],
        "coverage_missing_windows": None,
        "window_count": None,
        "requested_pixels_per_cadence": None,
        "acquisition_cache_hit": None,
        "mosaic_cache_hit": None,
        "validation_path": None,
    }


def target_coverage_incomplete_outcome(candidate_rank, exc):
    row = internal_error_outcome(candidate_rank, exc)
    row["status"] = "target_coverage_incomplete"
    row["coverage_missing_windows"] = [
        {
            "epoch_label": item["epoch_label"],
            "window_index": int(item["window_index"]),
            "sector": int(item["sector"]),
            "available_sectors": item["available_sectors"],
        }
        for item in getattr(exc, "missing_windows", [])
    ]
    return row


def scan_reuse_outcome_from_payload(payload, validation_path):
    selected = payload.get("selected_chain")
    quality = payload.get("chain_quality") or {}
    chain_status = payload["chain_outcome"]["status"]
    if chain_status == "no_complete_chain":
        status = "preexisting_scan_no_complete_chain"
    elif quality.get("triage_status") == "reviewable_lead":
        status = "preexisting_scan_reviewable_lead"
    else:
        status = "preexisting_scan_unconfirmed_or_rejected"
    return {
        "candidate_rank": int(payload["inputs"]["candidate_rank"]),
        "status": status,
        "chain_status": chain_status,
        "reason": payload["chain_outcome"].get("reason"),
        "score": None if selected is None else selected.get("score"),
        "distance_au": None if selected is None else selected.get("distance_au"),
        "nearest_alternative_chain_score_ratio": (
            None if selected is None else selected.get("nearest_alternative_chain_score_ratio")
        ),
        "chain_triage_status": quality.get("triage_status"),
        "chain_quality_flags": quality.get("flags") or [],
        "coverage_missing_windows": None,
        "window_count": 0,
        "requested_pixels_per_cadence": 0,
        "acquisition_cache_hit": None,
        "mosaic_cache_hit": None,
        "validation_path": portable_path(validation_path),
    }


def canonical_target_epochs(target_epochs):
    if target_epochs is None:
        return None
    return {
        label: {
            "sector": int(row["sector"]),
            "reference_epoch_btjd": float(row["reference_epoch_btjd"]),
            "pixel_scale_deg": None if row.get("pixel_scale_deg") is None else float(row["pixel_scale_deg"]),
        }
        for label, row in sorted(target_epochs.items())
    }


def merge_scan_derived_pixel_scales(target_epochs, scan_derived_epochs):
    """Fill omitted explicit target scales from the matching scan metrics."""
    if target_epochs is None or scan_derived_epochs is None:
        return target_epochs
    merged = dict(target_epochs)
    for label, derived in scan_derived_epochs.items():
        explicit = merged.get(label)
        if explicit is not None and explicit.get("pixel_scale_deg") is None:
            explicit = dict(explicit)
            explicit["pixel_scale_deg"] = derived.get("pixel_scale_deg")
            merged[label] = explicit
    return merged


def validate_target_scan_epoch_consistency(target_epochs, scan_derived_epochs):
    if target_epochs is None or scan_derived_epochs is None:
        return
    for label, derived in scan_derived_epochs.items():
        explicit = target_epochs.get(label)
        if explicit is None:
            continue
        if int(explicit["sector"]) != int(derived["sector"]):
            raise ValueError(f"target epoch {label!r} sector does not match its scan metrics")
        if abs(float(explicit["reference_epoch_btjd"]) - float(derived["reference_epoch_btjd"])) > 1e-8:
            raise ValueError(f"target epoch {label!r} reference time does not match its scan metrics")
        if explicit.get("pixel_scale_deg") is not None and derived.get("pixel_scale_deg") is not None:
            if abs(float(explicit["pixel_scale_deg"]) - float(derived["pixel_scale_deg"])) > 1e-12:
                raise ValueError(f"target epoch {label!r} pixel scale does not match its scan metrics")


def summarize_status_counts(outcomes):
    counts = {}
    for row in outcomes:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    return counts


def run_candidate_batch(output_root=DEFAULT_BATCH_OUTPUT_ROOT, discovery_scan_path=DISCOVERY_SCAN,
                        discovery_fits_path=DISCOVERY_FITS, gaia_cache_path=DISCOVERY_GAIA_CACHE,
                        residual_cache_path=DISCOVERY_RESIDUAL_CACHE, ephemeris_cache_dir=EPHEMERIS_CACHE,
                        target_epochs=None, target_scan_specs=None, scan_reuse_only=False,
                        candidate_ranks=None, max_candidates=None,
                        max_windows=None, max_pixels_per_cadence=None,
                        acquire_workers=2, scan_workers=1, scan_args=None, continue_on_error=True):
    started = time.time()
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    discovery_scan_path = Path(discovery_scan_path)
    scan_metrics = json.loads(discovery_scan_path.read_text())
    ranks = select_candidate_ranks(scan_metrics, requested=candidate_ranks, max_candidates=max_candidates)
    scan_derived_epochs = scan_derived_target_epochs(target_scan_specs) if target_scan_specs else None
    validate_target_scan_epoch_consistency(target_epochs, scan_derived_epochs)
    target_epochs = merge_scan_derived_pixel_scales(target_epochs, scan_derived_epochs)
    if target_epochs is None and scan_derived_epochs is not None:
        target_epochs = scan_derived_epochs
    if target_epochs is None:
        if discovery_scan_path.resolve() != DISCOVERY_SCAN.resolve():
            raise ValueError("custom discovery scans require explicit target epochs or target scan metrics")
        target_epochs = default_target_epochs()
    if max_candidates is not None and int(max_candidates) < 1:
        raise ValueError("max_candidates must be positive")
    for name, value in (("max_windows", max_windows), ("max_pixels_per_cadence", max_pixels_per_cadence)):
        if value is not None and int(value) < 1:
            raise ValueError(f"{name} must be positive")
    outcomes = []
    for rank in ranks:
        candidate_root = output_root / f"candidate-rank-{rank}"
        validation_path = candidate_root / "moving-followup-closed-loop-validation.json"
        try:
            if scan_reuse_only:
                if not target_scan_specs:
                    raise ValueError("scan_reuse_only requires target scan metrics/FITS inputs")
                response_path = candidate_root / "tracklet-response.json"
                _, rho_grid = infer_response_rho_grid(
                    discovery_scan_path, discovery_fits_path, gaia_cache_path, residual_cache_path,
                    ephemeris_cache_dir, response_path, candidate_rank=rank,
                )
                immutable_response_path = content_addressed_copy(response_path, "tracklet-response")
                validation_path = candidate_root / "moving-followup-scan-reuse-validation.json"
                payload = evaluate_preexisting_scan_link(
                    discovery_scan_path, discovery_fits_path, target_scan_specs, ephemeris_cache_dir,
                    rho_grid, candidate_rank=rank, out_path=validation_path,
                    tracklet_response_path=immutable_response_path,
                )
                immutable_validation_path = content_addressed_copy(
                    validation_path, "moving-followup-scan-reuse-validation",
                )
                outcomes.append(scan_reuse_outcome_from_payload(payload, immutable_validation_path))
                continue
            payload = run_closed_loop(
                output_root=candidate_root,
                discovery_scan_path=discovery_scan_path,
                discovery_fits_path=discovery_fits_path,
                gaia_cache_path=gaia_cache_path,
                residual_cache_path=residual_cache_path,
                ephemeris_cache_dir=ephemeris_cache_dir,
                target_epochs=target_epochs,
                candidate_rank=rank,
                scan_args=scan_args or BATCH_DEFAULT_SCAN_ARGS,
                acquire_workers=acquire_workers,
                scan_workers=scan_workers,
                max_windows=max_windows,
                max_pixels_per_cadence=max_pixels_per_cadence,
            )
            immutable_validation_path = content_addressed_copy(
                validation_path, "moving-followup-closed-loop-validation",
            )
            outcomes.append(outcome_from_payload(payload, immutable_validation_path))
        except Exception as exc:  # batch isolation: one candidate must not erase other outcomes
            if not continue_on_error:
                raise
            if isinstance(exc, PlannedWindowCoverageError):
                outcomes.append(target_coverage_incomplete_outcome(rank, exc))
            elif isinstance(exc, ValueError) and (
                "not a positive quadratic peak" in str(exc)
                or "outside the distance grid" in str(exc)
            ):
                # terminal candidate property: the response cannot support chaining at any
                # distance, so retrying would redownload the same windows and refail forever
                row = internal_error_outcome(rank, exc)
                row["status"] = "unchainable_response"
                outcomes.append(row)
            elif isinstance(exc, MosaicGpuMemoryExceeded):
                # terminal hardware ceiling on the T4: retrying the same mosaic
                # deterministically OOMs, so this is a documented physical limit
                row = internal_error_outcome(rank, exc)
                row["status"] = "gpu_memory_exceeded"
                outcomes.append(row)
            else:
                outcomes.append(internal_error_outcome(rank, exc))
    payload = blind_search.json_ready({
        "schema": "astro-moving-followup-candidate-batch-v2",
        "generated_by": "experiments/tess-tno2-sector19/moving_followup_batch.py",
        "inputs": {
            "discovery_scan_sha256": sha256_file(discovery_scan_path),
            "discovery_fits_sha256": sha256_file(discovery_fits_path),
            "candidate_ranks": ranks,
            "target_epochs": canonical_target_epochs(target_epochs),
            "target_scan_sha256_by_epoch": None if not target_scan_specs else {
                label: sha256_file(spec["scan_path"]) for label, spec in sorted(target_scan_specs.items())
            },
        },
        "policy": {
            "max_candidates": None if max_candidates is None else int(max_candidates),
            "max_windows": None if max_windows is None else int(max_windows),
            "max_pixels_per_cadence": None if max_pixels_per_cadence is None else int(max_pixels_per_cadence),
            "scan_args": list(scan_args or BATCH_DEFAULT_SCAN_ARGS),
            "continue_on_error": bool(continue_on_error),
            "scan_reuse_only": bool(scan_reuse_only),
        },
        "status_counts": summarize_status_counts(outcomes),
        "outcomes": outcomes,
        "limitations": [
            "candidate outcomes are truth-free through selection and linking; no_complete_chain and cost_skipped outcomes are explicit rather than exceptions",
            "acquisition cost is a requested-window/pixel triage proxy, not a calibrated network/runtime budget",
            "internal_error preserves batch evidence but still requires code or operational investigation before scientific interpretation",
            "the current scheduler does not yet merge overlapping acquisitions across different candidates; cost limits are therefore essential for batch scale-up",
            "preexisting fixed-center scan reuse is a fast positive-evidence triage layer; because those scan units are geometrically incomplete, no-chain reuse outcomes are not evidence of physical absence",
            "target_coverage_incomplete means at least one planned window center lies outside the requested sector and is not a physical non-detection; partial-window positive-evidence scanning is not yet implemented",
        ],
        "runtime_seconds": time.time() - started,
    })
    out_path = output_root / "moving-followup-candidate-batch.json"
    compact_write(payload, out_path)
    return payload


def parse_ranks(value):
    if not value:
        return None
    return [int(part) for part in value.split(",") if part]


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=DEFAULT_BATCH_OUTPUT_ROOT)
    parser.add_argument("--discovery-scan", type=Path, default=DISCOVERY_SCAN)
    parser.add_argument("--discovery-fits", type=Path, default=DISCOVERY_FITS)
    parser.add_argument("--gaia-cache", type=Path, default=DISCOVERY_GAIA_CACHE)
    parser.add_argument("--residual-cache", type=Path, default=DISCOVERY_RESIDUAL_CACHE)
    parser.add_argument("--ephemeris-cache", type=Path, default=EPHEMERIS_CACHE)
    parser.add_argument("--candidate-ranks", type=parse_ranks, default=None)
    parser.add_argument("--max-candidates", type=int, default=None)
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--max-pixels-per-cadence", type=int, default=None)
    parser.add_argument("--acquire-workers", type=int, default=2)
    parser.add_argument("--scan-workers", type=int, default=1)
    parser.add_argument("--target-epoch", action="append", default=[], help="label=sector:reference_btjd[:pixel_scale_deg]; repeatable")
    parser.add_argument("--target-scan", action="append", default=[], help="label=scan_metrics_path,fits_path; repeatable")
    parser.add_argument("--scan-reuse-only", action="store_true", help="link only against existing target scans; do not acquire followup windows")
    parser.add_argument("--gpu-chunk-size", type=int, default=None,
                        help="matched-filter scan GPU velocity-chunk size override for large mosaic scans")
    parser.add_argument("--stop-on-error", action="store_true")
    args = parser.parse_args(argv)
    target_epochs = dict(parse_target_epoch_spec(value) for value in args.target_epoch) or None
    target_scan_specs = dict(parse_target_scan_spec(value) for value in args.target_scan) or None
    payload = run_candidate_batch(
        output_root=args.output_root,
        discovery_scan_path=args.discovery_scan,
        discovery_fits_path=args.discovery_fits,
        gaia_cache_path=args.gaia_cache,
        residual_cache_path=args.residual_cache,
        ephemeris_cache_dir=args.ephemeris_cache,
        target_epochs=target_epochs,
        target_scan_specs=target_scan_specs,
        scan_reuse_only=args.scan_reuse_only,
        candidate_ranks=args.candidate_ranks,
        max_candidates=args.max_candidates,
        max_windows=args.max_windows,
        max_pixels_per_cadence=args.max_pixels_per_cadence,
        acquire_workers=args.acquire_workers,
        scan_workers=args.scan_workers,
        scan_args=None if args.gpu_chunk_size is None else [*BATCH_DEFAULT_SCAN_ARGS, "--gpu-chunk-size", str(args.gpu_chunk_size)],
        continue_on_error=not args.stop_on_error,
    )
    print(json.dumps({"candidate_ranks": payload["inputs"]["candidate_ranks"], "status_counts": payload["status_counts"]}, sort_keys=True))


if __name__ == "__main__":
    main()
