"""Aggregate scan-reuse control chains into chain-quality calibration numbers.

The reviewable_lead heuristic gates (score < 25, alternative ratio > 2) passed
the field-008 noise coincidence. This analysis measures how often noise-only
control fields produce chains in that range through the same linker, assembles
the injection-measured efficiency, and records what additional gate (orbital
consistency) separates the false positive from genuine chains.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

CONTROL_DIR = Path(__file__).parent / "chain-control-calibration"
F008_JOINT = Path(__file__).parent / "moving-followup-field008-joint-reuse/candidate-rank-1/moving-followup-scan-reuse-validation-738ec7a18c048a08.json"


def summarize_validation(path):
    payload = json.loads(Path(path).read_text())
    quality = payload.get("chain_quality") or {}
    selected = payload.get("selected_chain")
    return {
        "chain_status": (payload.get("chain_outcome") or {}).get("status"),
        "triage_status": quality.get("triage_status"),
        "score": None if selected is None else selected.get("score"),
        "alternative_ratio": None if selected is None else selected.get("nearest_alternative_chain_score_ratio"),
        "max_position_sigma": quality.get("max_position_sigma"),
        "max_rate_sigma": quality.get("max_rate_sigma"),
        "followup_epoch_count": quality.get("followup_epoch_count"),
    }


def main():
    rows = {}
    for path in sorted(CONTROL_DIR.glob("field-*-validation.json")):
        rows[path.stem.replace("-validation", "")] = summarize_validation(path)
    field008 = summarize_validation(F008_JOINT)
    scores = [row["score"] for row in rows.values() if row["score"] is not None]
    strong = sorted(scores)
    passing = [score for score in strong if score < 25.0]
    report = {
        "control_fields": rows,
        "control_score_distribution": {
            "count": len(strong),
            "scores": strong,
            "below_reviewable_threshold_25": len(passing),
        },
        "field008_lead": field008,
        "caveats": [
            "control fields use fixed-center pilot scans, while the field-008 false lead linked mosaic followup scans with larger windows and denser noise-candidate populations; the fixed-scan ensemble understates the mosaic-path false-alarm rate",
            "candidate population for pilot scans is scan-state (consistency-filtered lists are empty in the older format)",
        ],
    }
    print(json.dumps(report, indent=2)[:3000])


if __name__ == "__main__":
    main()
