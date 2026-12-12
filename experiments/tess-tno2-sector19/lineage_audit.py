"""Audit immutable blind-chain lineage through downstream TESS measurements."""
import argparse
import json
from pathlib import Path

import numpy as np

from artifact_manifest import sha256_file

from blind_search import json_ready

SECTORS = ("s19", "s59", "s73")


ASTROMETRY_KEYS = ("jd", "ra_deg", "dec_deg", "dra_deg_day", "ddec_deg_day")


def measurement_inputs_match(measurement, row):
    observation = measurement["observation"]
    covariance_equal = np.array_equal(
        np.asarray(observation["measurement_covariance"], dtype=float),
        np.asarray(row.get("measurement_covariance"), dtype=float),
    )
    return covariance_equal and all(
        float(row.get(key, np.nan)) == float(observation[key])
        for key in ASTROMETRY_KEYS
    )


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def position_delta(a, b):
    return float(np.hypot(float(a["x"]) - float(b["x"]), float(a["y"]) - float(b["y"])))

DOWNSTREAM_POSTERIOR_ARTIFACTS = (
    "ztf-extended-validation/ztf-extended-validation-metrics.json",
    "ztf-2023g-validation/ztf-extended-validation-metrics.json",
    "ztf-2025-validation/ztf-extended-validation-metrics.json",
    "ztf-2025g-validation/ztf-extended-validation-metrics.json",
    "ztf-2026pre-validation/ztf-extended-validation-metrics.json",
    "ztf-2026pre-nightly-validation/ztf-extended-validation-metrics.json",
    "ztf-extendedps1-scan-2023-s160-metrics.json",
    "ztf-extendedps1-2023g-scan-s160-metrics.json",
    "ztf-extendedps1-scan-2020-2024-metrics.json",
    "ztf-extendedps1-2025-scan-metrics.json",
    "ztf-extendedps1-2025g-scan-metrics.json",
    "ztf-extendedps1-scan-2026pre-s160-metrics.json",
    "ztf-extendedps1-scan-2026pre-nightly-s160-metrics.json",
    "ztf-extendedps1-scan-2026pre-scalar-metrics.json",
    "ztf-extendedps1-scan-2026pre-nomask-metrics.json",
    "ztf-extendedps1-2023-subsets-metrics.json",
    "ztf-extendedps1-2023-leave-one-night-out-metrics.json",
    "ztf-extendedps1-2025-subsets-metrics.json",
    "ztf-extendedps1-2025-leave-one-night-out-metrics.json",
    "ztf-extendedps1-2025g-subsets-metrics.json",
    "ztf-extendedps1-2025g-leave-one-night-out-metrics.json",
    "ztf-extendedps1-2026pre-subsets-metrics.json",
    "ztf-extendedps1-2026pre-leave-one-night-out-metrics.json",
    "ztf-extendedps1-2026pre-nightly-leave-one-night-out-metrics.json",
    "ztf-extendedps1-2023r-local-injection-faint-metrics.json",
    "ztf-extendedps1-2023g-local-injection-faint-metrics.json",
    "ztf-extendedps1-2025-injection-metrics.json",
    "ztf-extendedps1-2025g-injection-metrics.json",
    "ztf-extendedps1-2026pre-injection-metrics.json",
    "ztf-extendedps1-2026pre-nightly-injection-metrics.json",
    "ztf-extendedps1-2023-cross-filter-metrics.json",
    "ztf-extendedps1-2025-cross-filter-metrics.json",
    "ztf-extendedps1-posterior-track-coverage-2023-metrics.json",
    "ztf-extendedps1-posterior-track-coverage-2026pre-metrics.json",
    "igaps-extendedps1-catalog-validation-metrics.json",
    "igaps-extendedps1-orbit-consistency-metrics.json",
    "independent-posterior-convergence-metrics.json",
)


def audit_downstream_posterior_inputs(root=Path(".")):
    root = Path(root)
    posterior_path = root / "orbit-state-posterior-joint-extendedps1-imagelevel.json"
    posterior_sha256 = sha256_file(posterior_path)
    rows = []
    for relative in DOWNSTREAM_POSTERIOR_ARTIFACTS:
        path = root / relative
        row = {"path": relative, "exists": path.exists()}
        if path.exists():
            metrics = load_json(path)
            manifest = metrics.get("input_manifest") or {}
            row.update({
                "schema": metrics.get("schema"),
                "posterior_sha256_matches": manifest.get("posterior_sha256") == posterior_sha256,
                "ephemeris_time_scale": (metrics.get("time_scales") or {}).get("ephemeris_jd"),
            })
            row["passed"] = bool(row["schema"]) and bool(row["posterior_sha256_matches"]) and row["ephemeris_time_scale"] in (None, "TDB")
        else:
            row["passed"] = False
        rows.append(row)
    return {
        "posterior_sha256": posterior_sha256,
        "artifacts": rows,
        "all_passed": all(row["passed"] for row in rows),
    }



def audit_lineage(root=Path(".")):
    root = Path(root)
    chain_metrics = load_json(root / "production-chain-validation-metrics.json")
    chain = chain_metrics["top_physical_chain"]
    tess_rows = {
        row["label"]: row
        for row in load_json(root / "tess-image-level-observations.json")
    }
    ps1_rows = {
        row["label"]: row
        for row in load_json(root / "ps1-validation-imagelevel-metrics.json")["input_observations"]
    }
    extended_rows = {
        row["label"]: row
        for row in load_json(root / "ps1-extended-orbit-refit-metrics.json")["input_observations"]
    }
    posterior_rows = {
        row["label"]: row
        for row in load_json(root / "orbit-state-posterior-joint-extendedps1-imagelevel.json")["input_observations"]
    }
    rows = []
    for sector in SECTORS:
        expected = chain["epoch_positions"][sector]
        expected_rank = int(chain["epoch_ranks"][sector])
        measurement = load_json(root / f"image-measurement-{sector}.json")
        curve = load_json(root / f"curve-refine-exact-{sector}.json")
        scan_metrics = load_json(root / f"matched-filter-scan-metrics-{sector}.json")
        measurement_delta = position_delta(measurement["candidate"], expected)
        curve_delta = position_delta(curve["input_candidate"], expected)
        tess_lineage = (tess_rows[sector].get("measurement_lineage") or {})
        ps1_lineage = (ps1_rows[sector].get("measurement_lineage") or {})
        extended_lineage = (extended_rows[sector].get("measurement_lineage") or {})
        posterior_lineage = (posterior_rows[sector].get("measurement_lineage") or {})
        checks = {
            "measurement_seed_matches_chain": measurement_delta <= 1e-6,
            "measurement_rank_matches_chain": int(measurement["candidate_lineage"]["epoch_rank"]) == expected_rank,
            "measurement_marked_blind": measurement["candidate_lineage"]["selection"] == "blind-production-chain",
            "compressed_curve_seed_matches_chain": curve_delta <= 1e-6,
            "observation_lineage_matches": int(tess_lineage.get("epoch_rank", -1)) == expected_rank,
            "ps1_input_lineage_matches": int(ps1_lineage.get("epoch_rank", -1)) == expected_rank,
            "extended_refit_lineage_matches": int(extended_lineage.get("epoch_rank", -1)) == expected_rank,
            "posterior_input_lineage_matches": int(posterior_lineage.get("epoch_rank", -1)) == expected_rank,
            "observation_astrometry_matches_measurement": measurement_inputs_match(measurement, tess_rows[sector]),
            "ps1_input_astrometry_matches_measurement": measurement_inputs_match(measurement, ps1_rows[sector]),
            "extended_refit_astrometry_matches_measurement": measurement_inputs_match(measurement, extended_rows[sector]),
            "posterior_input_astrometry_matches_measurement": measurement_inputs_match(measurement, posterior_rows[sector]),
            "production_chain_artifact_is_truth_free": "post_selection_position_errors_px" not in chain,
            "production_scan_artifact_is_truth_free": not any(
                key in scan_metrics for key in (
                    "post_selection_benchmark_quadratic_truth",
                    "post_selection_candidate_matches",
                    "post_selection_two_stage_matches",
                )
            ),
            "curve_seed_has_chain_lineage": (curve.get("candidate_lineage") or {}).get("selection") == "blind-production-chain-position",
        }
        rows.append({
            "sector": sector,
            "expected_chain_rank": expected_rank,
            "measurement_seed_delta_px": measurement_delta,
            "compressed_curve_seed_delta_px": curve_delta,
            "checks": checks,
            "passed": all(checks.values()),
        })
    downstream = audit_downstream_posterior_inputs(root)
    return {
        "schema": "tno2-lineage-audit-v4-downstream-astrometry",
        "mode": "blind production-chain lineage audit through compressed and image-level TESS measurements",
        "production_chain_metrics": "production-chain-validation-metrics.json",
        "sectors": rows,
        "downstream_posterior_inputs": downstream,
        "all_passed": all(row["passed"] for row in rows) and downstream["all_passed"],
        "limitations": [
            "This audit verifies artifact lineage links and exact seed identity; it does not by itself regenerate posterior-dependent archival evidence.",
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("lineage-audit-metrics.json"))
    args = parser.parse_args()
    result = json_ready(audit_lineage(args.root))
    args.out.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "all_passed": result["all_passed"],
        "sectors": {row["sector"]: row["passed"] for row in result["sectors"]},
        "downstream_posterior_inputs": result["downstream_posterior_inputs"]["all_passed"],
    }, separators=(",", ":")), flush=True)
    if not result["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
