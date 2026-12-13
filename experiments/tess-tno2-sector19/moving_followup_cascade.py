"""Automated hierarchical moving-followup cascade reseeding."""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import blind_search  # noqa: E402
from gaia_starfield import sha256_file  # noqa: E402
from moving_followup_batch import (  # noqa: E402
    internal_error_outcome,
    merge_scan_derived_pixel_scales,
    outcome_from_payload,
    portable_path,
    validate_target_scan_epoch_consistency,
)
from moving_followup_closed_loop import (  # noqa: E402
    DEFAULT_SCAN_ARGS,
    DISCOVERY_FITS,
    DISCOVERY_GAIA_CACHE,
    DISCOVERY_RESIDUAL_CACHE,
    DISCOVERY_SCAN,
    EPHEMERIS_CACHE,
    content_addressed_copy,
    default_target_epochs,
    parse_target_epoch_spec,
    run_closed_loop,
)
from moving_followup_mosaic import compact_write  # noqa: E402
from moving_followup_scan_reuse import (  # noqa: E402
    evaluate_preexisting_scan_link,
    infer_response_rho_grid,
    parse_target_scan_spec,
    scan_derived_target_epochs,
)

EXPERIMENT = Path(__file__).resolve().parent
DEFAULT_CASCADE_OUTPUT_ROOT = EXPERIMENT / "moving-followup-cascade"
CASCADE_DEFAULT_SCAN_ARGS = [*DEFAULT_SCAN_ARGS, "--oriented-velocity-grid"]
CASCADE_CANDIDATE_POPULATION = "scan_state"


class CascadeEvidenceError(RuntimeError):
    """Raised when a completed hop lacks the mosaic evidence needed for reseeding."""


def parse_target_order(value):
    if not value:
        return None
    return [part for part in value.split(",") if part]


def ordered_cascade_targets(target_epoch_values=None, target_scan_values=None):
    """Parse ordered cascade targets, using scan metadata for timing/pixel scale."""
    explicit = {}
    explicit_order = []
    for value in target_epoch_values or []:
        label, row = parse_target_epoch_spec(value)
        if label in explicit:
            raise ValueError(f"duplicate cascade target epoch label: {label}")
        explicit[label] = row
        explicit_order.append(label)
    scan_specs = {}
    scan_order = []
    for value in target_scan_values or []:
        label, spec = parse_target_scan_spec(value)
        if label in scan_specs:
            raise ValueError(f"duplicate cascade target scan label: {label}")
        scan_specs[label] = spec
        scan_order.append(label)
    scan_rows = scan_derived_target_epochs(scan_specs) if scan_specs else None
    validate_target_scan_epoch_consistency(explicit or None, scan_rows)
    merged = merge_scan_derived_pixel_scales(explicit or None, scan_rows)
    rows = dict(scan_rows or {})
    rows.update(merged or {})
    order = []
    for label in [*scan_order, *explicit_order]:
        if label not in order:
            order.append(label)
    missing = [label for label in order if label not in rows]
    if missing:
        raise ValueError(f"cascade target metadata incomplete for labels: {missing}")
    missing_scale = [label for label in order if rows[label].get("pixel_scale_deg") is None]
    if missing_scale:
        raise ValueError(f"cascade target pixel scale missing for labels: {missing_scale}")
    return rows, order


def require_file_hash(path, expected_sha256, description):
    path = Path(path)
    if not path.is_file():
        raise CascadeEvidenceError(f"missing {description}: {path}")
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise CascadeEvidenceError(f"{description} hash mismatch for {path}: {actual} != {expected_sha256}")
    return path


def find_mosaic_manifest(hop_root, expected_sha256, extra_search_roots=None):
    candidates = sorted(Path(hop_root).glob("mosaic-execution-*/moving-followup-mosaic-execution-manifest.json"))
    for root in extra_search_roots or []:
        root = Path(root)
        direct = root / "moving-followup-mosaic-execution-manifest.json"
        if direct.exists():
            candidates.append(direct)
        candidates.extend(sorted(root.glob("mosaic-execution-*/moving-followup-mosaic-execution-manifest.json")))
        candidates.extend(sorted(root.glob("*/mosaic-execution-*/moving-followup-mosaic-execution-manifest.json")))
    for path in candidates:
        if sha256_file(path) == expected_sha256:
            return path, json.loads(path.read_text())
    raise CascadeEvidenceError(f"no mosaic execution manifest matches validation hash {expected_sha256}")


def locate_mosaic_scan_inputs(hop_root, validation_payload, epoch_label, extra_search_roots=None):
    """Recover exact scan/FITS/cache inputs from a completed one-epoch hop."""
    inputs = validation_payload.get("inputs") or {}
    expected_manifest_hash = inputs.get("mosaic_execution_manifest_sha256")
    if not expected_manifest_hash:
        raise CascadeEvidenceError("closed-loop validation lacks mosaic execution manifest provenance")
    _, manifest = find_mosaic_manifest(hop_root, expected_manifest_hash, extra_search_roots=extra_search_roots)
    epoch_rows = manifest.get("epochs") or {}
    if sorted(epoch_rows) != [epoch_label]:
        raise CascadeEvidenceError(f"hop mosaic epochs {sorted(epoch_rows)} do not match requested {epoch_label!r}")
    scan_rows = [row for row in manifest.get("scans", []) if row.get("epoch_label") == epoch_label]
    if len(scan_rows) != 1:
        raise CascadeEvidenceError(f"hop does not contain exactly one {epoch_label} mosaic scan")
    scan_row = scan_rows[0]
    scan_metrics_path = require_file_hash(
        scan_row["scan_metrics_path"], scan_row["scan_metrics_sha256"], f"{epoch_label} mosaic scan metrics",
    )
    mosaic_dir = scan_metrics_path.parent.parent
    mosaic_fits_path = require_file_hash(
        mosaic_dir / "mosaic-binned.fits", scan_row["fits_sha256"], f"{epoch_label} mosaic FITS",
    )
    gaia_cache_path = mosaic_dir / "gaia-cache.ecsv"
    residual_cache_path = mosaic_dir / "gaia-residual-cache.npz"
    cache_inputs_complete = gaia_cache_path.is_file() and residual_cache_path.is_file()
    return {
        "scan_path": scan_metrics_path,
        "fits_path": mosaic_fits_path,
        "gaia_cache_path": gaia_cache_path,
        "residual_cache_path": residual_cache_path,
        "cache_inputs_complete": cache_inputs_complete,
    }


def reseed_from_hop_payload(payload, epoch_label):
    selected = payload.get("selected_chain")
    if selected is None:
        return None
    match = (selected.get("epoch_matches") or {}).get(epoch_label)
    if match is None:
        return None
    candidate = match.get("candidate") or {}
    return {
        "candidate_rank": int(candidate["rank"]),
        "paper_consistency_passed": bool(candidate.get("paper_consistency_passed")),
        "raw_matched_filter_snr": candidate.get("raw_matched_filter_snr"),
    }


def scan_inputs_from_hop_payload(hop_root, payload, epoch_label, extra_search_roots=None):
    scan_hashes = ((payload.get("execution") or {}).get("scan_metrics_sha256_by_epoch") or {})
    if epoch_label not in scan_hashes:
        return None
    return locate_mosaic_scan_inputs(hop_root, payload, epoch_label, extra_search_roots=extra_search_roots)


def hop_outcome(payload, validation_path, hop_index, epoch_label, input_candidate_rank):
    row = outcome_from_payload(payload, validation_path)
    row.update({
        "hop_index": int(hop_index),
        "epoch_label": epoch_label,
        "input_candidate_rank": int(input_candidate_rank),
        "matched_candidate_rank": None,
        "matched_consistency_passed": None,
    })
    reseed = reseed_from_hop_payload(payload, epoch_label)
    if reseed is not None:
        row["matched_candidate_rank"] = reseed["candidate_rank"]
        row["matched_consistency_passed"] = reseed["paper_consistency_passed"]
    return row


def cascade_error_outcome(exc, hop_index, epoch_label, input_candidate_rank):
    row = internal_error_outcome(input_candidate_rank, exc)
    row.update({
        "hop_index": int(hop_index),
        "epoch_label": epoch_label,
        "input_candidate_rank": int(input_candidate_rank),
        "matched_candidate_rank": None,
        "matched_consistency_passed": None,
    })
    return row


def summarize_status_counts(outcomes):
    counts = {}
    for row in outcomes:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    return counts


def joint_outcome_status(joint_payload):
    if joint_payload is None:
        return "cascade_no_followup_scan"
    chain_status = joint_payload["chain_outcome"]["status"]
    quality = joint_payload.get("chain_quality") or {}
    if chain_status == "no_complete_chain":
        return "cascade_joint_no_complete_chain"
    if quality.get("triage_status") == "reviewable_lead":
        return "cascade_reviewable_lead"
    return "cascade_unconfirmed_or_rejected"


def run_cascade(output_root=DEFAULT_CASCADE_OUTPUT_ROOT, discovery_scan_path=DISCOVERY_SCAN,
                discovery_fits_path=DISCOVERY_FITS, gaia_cache_path=DISCOVERY_GAIA_CACHE,
                residual_cache_path=DISCOVERY_RESIDUAL_CACHE, ephemeris_cache_dir=EPHEMERIS_CACHE,
                target_epochs=None, target_order=None, candidate_rank=1,
                max_windows=None, max_pixels_per_cadence=None, acquire_workers=2,
                scan_workers=1, scan_args=None, extra_cache_roots=None, continue_on_error=True):
    started = time.time()
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    discovery_scan_path = Path(discovery_scan_path)
    discovery_fits_path = Path(discovery_fits_path)
    gaia_cache_path = Path(gaia_cache_path)
    residual_cache_path = Path(residual_cache_path)
    ephemeris_cache_dir = Path(ephemeris_cache_dir)
    if target_epochs is None:
        target_epochs = default_target_epochs()
    if target_order is None:
        target_order = sorted(target_epochs)
    if sorted(target_order) != sorted(target_epochs):
        raise ValueError("target_order must contain exactly the target_epochs labels")
    if not target_order:
        raise ValueError("cascade requires at least one target epoch")
    missing_scale = [label for label in target_order if target_epochs[label].get("pixel_scale_deg") is None]
    if missing_scale:
        raise ValueError(f"cascade target pixel scale missing for labels: {missing_scale}")

    original_inputs = {
        "scan_path": discovery_scan_path,
        "fits_path": discovery_fits_path,
        "gaia_cache_path": gaia_cache_path,
        "residual_cache_path": residual_cache_path,
    }
    current_inputs = dict(original_inputs)
    current_rank = int(candidate_rank)
    outcomes = []
    acquired_scan_specs = {}
    original_response_path = None
    stop_reason = None
    scan_args = list(scan_args or CASCADE_DEFAULT_SCAN_ARGS)

    for hop_index, epoch_label in enumerate(target_order, start=1):
        hop_root = output_root / f"hop-{hop_index:02d}-{epoch_label}-rank-{current_rank}"
        validation_path = hop_root / "moving-followup-closed-loop-validation.json"
        try:
            payload = run_closed_loop(
                output_root=hop_root,
                discovery_scan_path=current_inputs["scan_path"],
                discovery_fits_path=current_inputs["fits_path"],
                gaia_cache_path=current_inputs["gaia_cache_path"],
                residual_cache_path=current_inputs["residual_cache_path"],
                ephemeris_cache_dir=ephemeris_cache_dir,
                target_epochs={epoch_label: target_epochs[epoch_label]},
                candidate_rank=current_rank,
                scan_args=scan_args,
                acquire_workers=acquire_workers,
                scan_workers=scan_workers,
                max_windows=max_windows,
                max_pixels_per_cadence=max_pixels_per_cadence,
                extra_cache_roots=extra_cache_roots,
                candidate_population=CASCADE_CANDIDATE_POPULATION,
            )
            immutable_validation_path = content_addressed_copy(
                validation_path, "moving-followup-closed-loop-validation",
            )
            row = hop_outcome(payload, immutable_validation_path, hop_index, epoch_label, current_rank)
            outcomes.append(row)
            if hop_index == 1:
                expected_response_hash = (payload.get("inputs") or {}).get("tracklet_response_sha256")
                hop_response_path = hop_root / "tracklet-response.json"
                if expected_response_hash and hop_response_path.is_file() and sha256_file(hop_response_path) == expected_response_hash:
                    original_response_path = hop_response_path
            try:
                scan_inputs = scan_inputs_from_hop_payload(
                    hop_root, payload, epoch_label, extra_search_roots=extra_cache_roots,
                )
            except Exception as exc:
                if not continue_on_error:
                    raise
                row["reseed_error"] = f"{type(exc).__name__}: {exc}"
                stop_reason = f"stopped after {epoch_label}: reseed evidence unavailable"
                break
            if scan_inputs is not None:
                acquired_scan_specs[epoch_label] = {
                    "scan_path": scan_inputs["scan_path"],
                    "fits_path": scan_inputs["fits_path"],
                }
            reseed = reseed_from_hop_payload(payload, epoch_label)
            needs_reseed = hop_index < len(target_order)
            if scan_inputs is None:
                stop_reason = f"stopped after {epoch_label}: no followup scan evidence"
                break
            if needs_reseed and reseed is None:
                stop_reason = f"stopped after {epoch_label}: no selected followup scan candidate"
                break
            if needs_reseed and not scan_inputs.get("cache_inputs_complete", False):
                message = f"stopped after {epoch_label}: reseed cache evidence unavailable"
                if not continue_on_error:
                    raise CascadeEvidenceError(message)
                stop_reason = message
                break
            if needs_reseed:
                current_rank = int(reseed["candidate_rank"])
                current_inputs = scan_inputs
        except Exception as exc:  # preserve earlier hop evidence in the batch ledger
            if not continue_on_error:
                raise
            outcomes.append(cascade_error_outcome(exc, hop_index, epoch_label, current_rank))
            stop_reason = f"stopped after {epoch_label}: {type(exc).__name__}"
            break

    joint_payload = None
    joint_validation_path = None
    immutable_response_path = None
    if acquired_scan_specs:
        response_path = output_root / "tracklet-response.json"
        if original_response_path is not None and not response_path.exists():
            shutil.copyfile(original_response_path, response_path)
        _, rho_grid = infer_response_rho_grid(
            original_inputs["scan_path"], original_inputs["fits_path"],
            original_inputs["gaia_cache_path"], original_inputs["residual_cache_path"],
            ephemeris_cache_dir, response_path, candidate_rank=int(candidate_rank),
            candidate_population=CASCADE_CANDIDATE_POPULATION,
        )
        immutable_response_path = content_addressed_copy(response_path, "tracklet-response")
        joint_validation_path = output_root / "moving-followup-cascade-joint-validation.json"
        joint_payload = evaluate_preexisting_scan_link(
            original_inputs["scan_path"], original_inputs["fits_path"], acquired_scan_specs,
            ephemeris_cache_dir, rho_grid, candidate_rank=int(candidate_rank),
            out_path=joint_validation_path, tracklet_response_path=immutable_response_path,
            candidate_population=CASCADE_CANDIDATE_POPULATION,
        )
        joint_validation_path = content_addressed_copy(
            joint_validation_path, "moving-followup-cascade-joint-validation",
        )

    executed_labels = [row["epoch_label"] for row in outcomes]
    missing_labels = [label for label in target_order if label not in executed_labels]
    payload = blind_search.json_ready({
        "schema": "astro-moving-followup-cascade-v1",
        "generated_by": "experiments/tess-tno2-sector19/moving_followup_cascade.py",
        "inputs": {
            "discovery_scan_sha256": sha256_file(discovery_scan_path),
            "discovery_fits_sha256": sha256_file(discovery_fits_path),
            "candidate_rank": int(candidate_rank),
            "target_epochs": {
                label: {
                    "sector": int(target_epochs[label]["sector"]),
                    "reference_epoch_btjd": float(target_epochs[label]["reference_epoch_btjd"]),
                    "pixel_scale_deg": (
                        None if target_epochs[label].get("pixel_scale_deg") is None
                        else float(target_epochs[label]["pixel_scale_deg"])
                    ),
                }
                for label in target_order
            },
            "acquired_scan_sha256_by_epoch": {
                label: sha256_file(spec["scan_path"]) for label, spec in sorted(acquired_scan_specs.items())
            },
        },
        "policy": {
            "scan_args": scan_args,
            "max_windows": None if max_windows is None else int(max_windows),
            "max_pixels_per_cadence": None if max_pixels_per_cadence is None else int(max_pixels_per_cadence),
            "continue_on_error": bool(continue_on_error),
            "candidate_population": CASCADE_CANDIDATE_POPULATION,
            "extra_cache_roots": [str(path) for path in (extra_cache_roots or [])],
        },
        "final_status": joint_outcome_status(joint_payload),
        "stop_reason": stop_reason,
        "executed_target_epochs": executed_labels,
        "unexecuted_target_epochs": missing_labels,
        "status_counts": summarize_status_counts(outcomes),
        "hop_outcomes": outcomes,
        "joint_validation": {
            "path": None if joint_validation_path is None else portable_path(joint_validation_path),
            "sha256": None if joint_validation_path is None else sha256_file(joint_validation_path),
            "chain_outcome": None if joint_payload is None else joint_payload.get("chain_outcome"),
            "chain_quality": None if joint_payload is None else joint_payload.get("chain_quality"),
            "selected_chain": None if joint_payload is None else joint_payload.get("selected_chain"),
        },
        "limitations": [
            "cascade reseeding uses the selected scan-state match from each hop; it is not an orbital posterior update",
            "single-hop quality gates always lack two independent followup epochs and are operational evidence, not scientific rejection",
            "consistency-failed candidates may be used for reseeding because partial-track geometry can itself cause consistency failure; joint quality flags retain that caveat",
            "unexecuted or failed target epochs are positive-evidence gaps, not physical non-detections",
            "cost caps are enforced per hop; there is not yet a global adaptive acquisition budget across the cascade",
        ],
        "runtime_seconds": time.time() - started,
    })
    out_path = output_root / "moving-followup-cascade.json"
    compact_write(payload, out_path)
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=DEFAULT_CASCADE_OUTPUT_ROOT)
    parser.add_argument("--discovery-scan", type=Path, default=DISCOVERY_SCAN)
    parser.add_argument("--discovery-fits", type=Path, default=DISCOVERY_FITS)
    parser.add_argument("--gaia-cache", type=Path, default=DISCOVERY_GAIA_CACHE)
    parser.add_argument("--residual-cache", type=Path, default=DISCOVERY_RESIDUAL_CACHE)
    parser.add_argument("--ephemeris-cache", type=Path, default=EPHEMERIS_CACHE)
    parser.add_argument("--candidate-rank", type=int, default=1)
    parser.add_argument("--target-epoch", action="append", default=[], help="label=sector:reference_btjd[:pixel_scale_deg]; repeatable in cascade order")
    parser.add_argument("--target-scan", action="append", default=[], help="label=scan_metrics_path,fits_path; repeatable metadata source in cascade order")
    parser.add_argument("--target-order", type=parse_target_order, default=None, help="comma-separated target labels; required only when mixed scan/epoch inputs need non-default ordering")
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--max-pixels-per-cadence", type=int, default=None)
    parser.add_argument("--acquire-workers", type=int, default=2)
    parser.add_argument("--scan-workers", type=int, default=1)
    parser.add_argument("--cache-search-root", type=Path, action="append", default=[], help="additional output/cache root to search for semantically matching acquisitions/mosaics; repeatable")
    parser.add_argument("--stop-on-error", action="store_true")
    args = parser.parse_args(argv)
    if args.target_epoch or args.target_scan:
        target_epochs, target_order = ordered_cascade_targets(args.target_epoch, args.target_scan)
        if args.target_order is not None:
            target_order = args.target_order
    else:
        target_epochs, target_order = None, args.target_order
    payload = run_cascade(
        output_root=args.output_root,
        discovery_scan_path=args.discovery_scan,
        discovery_fits_path=args.discovery_fits,
        gaia_cache_path=args.gaia_cache,
        residual_cache_path=args.residual_cache,
        ephemeris_cache_dir=args.ephemeris_cache,
        target_epochs=target_epochs,
        target_order=target_order,
        candidate_rank=args.candidate_rank,
        max_windows=args.max_windows,
        max_pixels_per_cadence=args.max_pixels_per_cadence,
        acquire_workers=args.acquire_workers,
        scan_workers=args.scan_workers,
        extra_cache_roots=args.cache_search_root,
        continue_on_error=not args.stop_on_error,
    )
    print(json.dumps({
        "final_status": payload["final_status"],
        "status_counts": payload["status_counts"],
        "executed_target_epochs": payload["executed_target_epochs"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
