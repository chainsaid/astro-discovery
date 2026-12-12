"""Compact truth-free candidate triage artifacts for mining pilots."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .runner import sha256_file

TRIAGE_SCHEMA = "astro-mining-candidate-triage-v1"
TRIAGE_INDEX_SCHEMA = "astro-mining-candidate-triage-index-v1"


def chain_features(row: dict, index: int) -> dict:
    positions = row.get("epoch_positions", {})
    z_values = [float(position["z"]) for position in positions.values() if "z" in position]
    residuals = [float(value) for value in row.get("normalized_residuals", [])]
    rate_xi = float(row.get("heliocentric_rate_xi_deg_day", math.nan))
    rate_eta = float(row.get("heliocentric_rate_eta_deg_day", math.nan))
    flags = ["known-object-screen-not-run"]
    max_abs_residual = max((abs(value) for value in residuals), default=None)
    if max_abs_residual is not None and max_abs_residual > 5.0:
        flags.append("large-normalized-chain-residual")
    physical_chain_rank = int(row.get("physical_chain_rank", index))
    return {
        "triage_id": f"physical-chain-{physical_chain_rank}",
        "review_state": "pending",
        "chain_rank": int(row.get("chain_rank", index)),
        "physical_chain_rank": physical_chain_rank,
        "chi2": float(row["chi2"]),
        "dof": int(row["dof"]),
        "distance_au": None if row.get("distance_au") is None else float(row["distance_au"]),
        "parallax_deg": None if row.get("parallax_deg") is None else float(row["parallax_deg"]),
        "heliocentric_rate_deg_day": [rate_xi, rate_eta],
        "heliocentric_speed_deg_day": float(math.hypot(rate_xi, rate_eta)),
        "epoch_count": int(len(positions)),
        "epoch_ranks": row.get("epoch_ranks", {}),
        "epoch_positions": positions,
        "min_epoch_z": None if not z_values else float(min(z_values)),
        "mean_epoch_z": None if not z_values else float(sum(z_values) / len(z_values)),
        "max_abs_normalized_residual": max_abs_residual,
        "screening": {
            "known_objects": "not-run",
            "artifact_classification": "unscreened",
        },
        "flags": flags,
    }


def build_triage(chain_metrics: dict, chain_metrics_path: str | Path, max_chains: int = 10, field_label: str = "default") -> dict:
    if chain_metrics.get("schema") != "tno2-production-chain-validation-v2-truthfree":
        raise ValueError("candidate triage requires a truth-free production-chain artifact")
    rows = chain_metrics.get("top_physical_chains") or []
    candidates = [chain_features(row, index + 1) for index, row in enumerate(rows[:max_chains])]
    separation = chain_metrics.get("physical_chi2_separation")
    for row in candidates:
        row["physical_chi2_separation"] = separation
    if separation is not None and float(separation) < 10.0 and candidates:
        candidates[0]["flags"].append("small-chi2-separation-from-next-chain")
    return {
        "schema": TRIAGE_SCHEMA,
        "field_label": str(field_label),
        "mode": "truth-free compact triage queue derived from production cross-epoch chains; known-object and artifact screens are explicit pending states",
        "source_chain_metrics": {
            "path": str(chain_metrics_path),
            "sha256": sha256_file(chain_metrics_path),
        },
        "candidate_count": int(len(candidates)),
        "physical_chain_count": chain_metrics.get("physical_chain_count"),
        "chain_count": chain_metrics.get("chain_count"),
        "physical_chi2_separation": separation,
        "candidates": candidates,
    }


def build_triage_index(artifacts: list[tuple[str | Path, dict]]) -> dict:
    sources = []
    candidates = []
    for path, payload in artifacts:
        if payload.get("schema") not in {TRIAGE_SCHEMA, "astro-mining-candidate-triage-v2-screened"}:
            raise ValueError(f"triage artifact has unsupported schema: {path}")
        source_index = len(sources)
        sources.append({
            "path": str(path),
            "sha256": sha256_file(path),
            "field_label": payload.get("field_label", "default"),
        })
        field_label = str(payload.get("field_label", "default"))
        for row in payload.get("candidates", []):
            candidates.append({
                "triage_key": f"{field_label}:{row['triage_id']}",
                "field_label": field_label,
                "source_artifact_index": source_index,
                "review_state": row.get("review_state", "pending"),
                "chain_rank": row.get("chain_rank"),
                "physical_chain_rank": row.get("physical_chain_rank"),
                "chi2": row.get("chi2"),
                "dof": row.get("dof"),
                "distance_au": row.get("distance_au"),
                "heliocentric_speed_deg_day": row.get("heliocentric_speed_deg_day"),
                "epoch_count": row.get("epoch_count"),
                "epoch_ranks": row.get("epoch_ranks"),
                "epoch_positions": row.get("epoch_positions"),
                "physical_chi2_separation": row.get("physical_chi2_separation"),
                "min_epoch_z": row.get("min_epoch_z"),
                "mean_epoch_z": row.get("mean_epoch_z"),
                "max_abs_normalized_residual": row.get("max_abs_normalized_residual"),
                "screening": row.get("screening"),
                "flags": row.get("flags", []),
            })
    candidates.sort(key=lambda row: (float("inf") if row["chi2"] is None else float(row["chi2"])))
    return {
        "schema": TRIAGE_INDEX_SCHEMA,
        "mode": "cross-field truth-free candidate triage index; screening states remain explicit until known-object/artifact screens run",
        "source_artifacts": sources,
        "candidate_count": int(len(candidates)),
        "candidates": candidates,
    }


def triage_index_main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    artifacts = []
    for value in args.artifact:
        path = Path(value)
        artifacts.append((path, json.loads(path.read_text(encoding="utf-8"))))
    result = build_triage_index(artifacts)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(args.out), "candidate_count": result["candidate_count"]}, separators=(",", ":")))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--chain-metrics", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-chains", type=int, default=10)
    parser.add_argument("--field-label", default="default")
    args = parser.parse_args(argv)
    chain_metrics = json.loads(args.chain_metrics.read_text(encoding="utf-8"))
    result = build_triage(chain_metrics, args.chain_metrics, max_chains=args.max_chains, field_label=args.field_label)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(args.out), "candidate_count": result["candidate_count"]}, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
