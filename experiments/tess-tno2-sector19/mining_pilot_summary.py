"""Summarize a completed field-centric mining pilot without exposing benchmark truth."""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from astro_discovery.mining import load_config
from astro_discovery.mining.planner import (
    archive_index_path,
    chain_metrics_path,
    injection_metrics_path,
    measurement_path,
    scan_metrics_path,
    screened_triage_path,
    ztf_archive_summary_path,
)

SUMMARY_SCHEMA = "astro-mining-pilot-summary-v1"


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def finite(value):
    return value is not None and np.isfinite(value)


def summarize_scan_metrics(rows):
    failure_counts = Counter()
    candidate_rows = []
    calibrated_count = 0
    snr_at_least_7 = 0
    z_values = []
    retained_bins = []
    input_bins = []
    finite_fraction_min = []
    for field_label, epoch_label, metrics in rows:
        retained_bins.append(metrics.get("retained_bins"))
        input_bins.append(metrics.get("input_bins"))
        if finite(metrics.get("finite_fraction_min")):
            finite_fraction_min.append(float(metrics["finite_fraction_min"]))
        for row in metrics.get("post_selection_candidate_matched_calibrations", []) or []:
            calibrated_count += 1
            fixed = row.get("fixed_trial") or {}
            z = fixed.get("calibrated_matched_filter_snr")
            if finite(z):
                z_values.append(float(z))
                snr_at_least_7 += float(z) >= 7.0
            checks = (row.get("paper_consistency") or {}).get("checks") or {}
            for key, passed in checks.items():
                if not passed:
                    failure_counts[key] += 1
            if (row.get("paper_consistency") or {}).get("passed"):
                candidate_rows.append({
                    "field": field_label,
                    "epoch": epoch_label,
                    "rank": row.get("rank"),
                    "x": row.get("x"),
                    "y": row.get("y"),
                    "vx": row.get("vx"),
                    "vy": row.get("vy"),
                    "calibrated_snr": z,
                    "coverage_fraction": row.get("coverage_fraction"),
                    "random_path_score": row.get("random_path_score"),
                    "same_path_local_score": row.get("same_path_local_score"),
                })
    return {
        "epoch_count": len(rows),
        "input_bins": int(sum(x or 0 for x in input_bins)),
        "retained_bins": int(sum(x or 0 for x in retained_bins)),
        "finite_fraction_min": min(finite_fraction_min) if finite_fraction_min else None,
        "calibrated_candidate_rows": int(calibrated_count),
        "calibrated_snr_at_least_7_count": int(snr_at_least_7),
        "consistency_passing_candidate_count": int(len(candidate_rows)),
        "consistency_failure_counts": dict(sorted(failure_counts.items())),
        "max_calibrated_snr": max(z_values) if z_values else None,
        "consistency_passing_candidates": candidate_rows,
    }


def summarize_injections(rows, fluxes, expected_epoch_counts=None):
    by_flux = {}
    missing_epoch_count = 0
    for flux in fluxes:
        count = recovered = 0
        consistency_count = consistency_recovered = 0
        incomplete_epochs = []
        consistency_incomplete_epochs = []
        consistency_epoch_fractions = defaultdict(dict)
        for field_label, epoch_label, metrics in rows:
            summary = (metrics.get("flux_summary") or {}).get(str(flux))
            if summary is None:
                missing_epoch_count += 1
                continue
            count += int(summary.get("count") or 0)
            recovered += int(summary.get("recovered") or 0)
            if summary.get("recovery_fraction") != 1.0:
                incomplete_epochs.append({
                    "field": field_label,
                    "epoch": epoch_label,
                    "recovered": summary.get("recovered"),
                    "count": summary.get("count"),
                })
            if "consistency_filtered_recovered" in summary:
                epoch_count = int(summary.get("count") or 0)
                consistency_count += epoch_count
                epoch_recovered = int(summary.get("consistency_filtered_recovered") or 0)
                consistency_recovered += epoch_recovered
                if epoch_count:
                    consistency_epoch_fractions[field_label][epoch_label] = epoch_recovered / epoch_count
                if summary.get("consistency_filtered_recovery_fraction") != 1.0:
                    consistency_incomplete_epochs.append({
                        "field": field_label,
                        "epoch": epoch_label,
                        "recovered": summary.get("consistency_filtered_recovered"),
                        "count": summary.get("count"),
                    })
        joint_estimates = {}
        incomplete_joint_fields = []
        for field_label, epoch_fractions in sorted(consistency_epoch_fractions.items()):
            expected_count = None if expected_epoch_counts is None else expected_epoch_counts.get(field_label)
            if expected_count is not None and len(epoch_fractions) < int(expected_count):
                incomplete_joint_fields.append(field_label)
                continue
            joint = 1.0
            for fraction in epoch_fractions.values():
                joint *= fraction
            joint_estimates[field_label] = joint
        joint_values = list(joint_estimates.values())
        by_flux[str(flux)] = {
            "injection_count": count,
            "recovered_count": recovered,
            "recovery_fraction": recovered / count if count else None,
            "consistency_filtered_injection_count": consistency_count,
            "consistency_filtered_recovered_count": consistency_recovered,
            "consistency_filtered_recovery_fraction": consistency_recovered / consistency_count if consistency_count else None,
            "incomplete_epochs": incomplete_epochs,
            "consistency_incomplete_epochs": consistency_incomplete_epochs,
            "independent_epoch_joint_recovery_estimate": {
                "by_field": joint_estimates,
                "incomplete_fields": incomplete_joint_fields,
                "mean": float(np.mean(joint_values)) if joint_values else None,
                "min": min(joint_values) if joint_values else None,
                "max": max(joint_values) if joint_values else None,
                "model": "product of per-epoch consistency-filtered injection recovery fractions assuming independent epochs; not an end-to-end physical-chain injection test",
            },
        }
    return {"by_flux": by_flux, "missing_flux_summary_count": int(missing_epoch_count)}


def build_summary(config_path):
    config = load_config(Path(config_path))
    scan_rows = []
    missing_scans = []
    injection_rows = []
    missing_injections = []
    fields = []
    pixel_scales = []
    chain_physical_total = 0
    chain_total = 0
    screened_candidate_total = 0
    archive_statuses = Counter()
    measurement_statuses = Counter()
    chain_enabled = config.stage_enabled("chain")
    screen_enabled = config.stage_enabled("screen")
    injection_enabled = config.stage_enabled("injection")
    measurement_enabled = config.stage_enabled("measurement")
    archive_enabled = config.stage_enabled("archive")
    for field in config.fields:
        chain = (read_json(chain_metrics_path(config, field)) or {}) if chain_enabled else {}
        screened = (read_json(screened_triage_path(config, field)) or {}) if screen_enabled else {}
        chain_count = int(chain.get("chain_count") or 0)
        physical_count = int(chain.get("physical_chain_count") or 0)
        chain_total += chain_count
        chain_physical_total += physical_count
        screened_candidate_total += int(screened.get("candidate_count") or 0)
        epoch_rows = []
        for epoch in field.epochs:
            scan_expected = config.stage_enabled("scan") or epoch.scan_metrics is not None
            scan = read_json(scan_metrics_path(config, field, epoch)) if scan_expected else None
            if scan_expected and scan is None:
                missing_scans.append(f"{field.label}:{epoch.label}")
            elif scan is not None:
                scan_rows.append((field.label, epoch.label, scan))
                if finite(scan.get("pixel_scale_deg")):
                    pixel_scales.append(float(scan["pixel_scale_deg"]))
            injection = None
            if injection_enabled:
                injection_path = injection_metrics_path(config, field, epoch.label)
                injection = read_json(injection_path)
                if injection is None:
                    missing_injections.append(f"{field.label}:{epoch.label}")
                else:
                    injection_rows.append((field.label, epoch.label, injection))
            if measurement_enabled:
                for rank in config.measurement_ranks:
                    measurement = read_json(measurement_path(config, field, epoch.label, rank))
                    if measurement is not None:
                        measurement_statuses[str(measurement.get("status", "present"))] += 1
            if archive_enabled:
                for rank in config.archive.ztf_physical_chain_ranks:
                    archive = read_json(ztf_archive_summary_path(config, field, rank, epoch.label))
                    if archive is not None:
                        archive_statuses[str(archive.get("status", "present"))] += 1
            epoch_rows.append({
                "label": epoch.label,
                "sector": epoch.sector,
                "scan_present": scan is not None,
                "injection_present": injection is not None,
                "consistency_candidates": int(scan.get("post_selection_consistency_filtered_count") or 0) if scan else None,
            })
        fields.append({
            "label": field.label,
            "epochs": epoch_rows,
            "chain_count": chain_count,
            "physical_chain_count": physical_count,
            "top_physical_chi2": (chain.get("top_physical_chain") or {}).get("chi2"),
            "screened_candidate_count": int(screened.get("candidate_count") or 0),
            "archive_index_present": archive_index_path(config, field).exists() if archive_enabled else False,
        })
    pixel_scale = float(np.median(pixel_scales)) if pixel_scales else 21.0 / 3600.0
    approximate_field_areas = []
    for field in config.fields:
        sizes = [float(epoch.size) for epoch in field.epochs if epoch.size is not None]
        side = (max(sizes) if sizes else 85.0) * pixel_scale
        approximate_field_areas.append(side * side)
    scan_summary = summarize_scan_metrics(scan_rows)
    expected_epoch_counts = {field.label: len(field.epochs) for field in config.fields}
    injection_summary = summarize_injections(injection_rows, config.injection.fluxes, expected_epoch_counts) if injection_enabled else {"by_flux": {}, "missing_flux_summary_count": 0}
    return {
        "schema": SUMMARY_SCHEMA,
        "config_name": config.name,
        "field_count": len(config.fields),
        "configured_epoch_count": sum(len(field.epochs) for field in config.fields),
        "stage_enabled": {
            "scan": config.stage_enabled("scan"),
            "injection": injection_enabled,
            "chain": chain_enabled,
            "screen": screen_enabled,
            "measurement": measurement_enabled,
            "archive": archive_enabled,
        },
        "approximate_nonoverlapping_unique_area_deg2": float(sum(approximate_field_areas)),
        "scan": {
            **scan_summary,
            "missing_epochs": missing_scans,
        },
        "injection": {
            **injection_summary,
            "missing_epochs": missing_injections,
        },
        "chain": {
            "chain_count": chain_total,
            "physical_chain_count": chain_physical_total,
            "screened_candidate_count": screened_candidate_total,
        },
        "measurement_status_counts": dict(sorted(measurement_statuses.items())),
        "archive_status_counts": dict(sorted(archive_statuses.items())),
        "fields": fields,
        "selection_caveat": "Single-epoch consistency candidates are scan artifacts or unlinked detections until cross-epoch lineage, measurement, and archive validation succeed; they are not discovery leads by themselves.",
        "area_caveat": "Area is the sum of square cutout areas and ignores overlap or missing edge coverage.",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = build_summary(args.config)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "out": str(args.out),
        "physical_chain_count": summary["chain"]["physical_chain_count"],
        "consistency_passing_candidate_count": summary["scan"]["consistency_passing_candidate_count"],
    }, separators=(",", ":")))


if __name__ == "__main__":
    main()
