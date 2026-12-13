import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "experiments" / "tess-tno2-sector19"))

from moving_followup_control_validation import compact_control_candidate  # noqa: E402


def test_compact_control_candidate_strips_internal_fields():
    row = {
        "rank": 2,
        "x": 10,
        "y": 20,
        "vx": -1.0,
        "vy": 0.2,
        "raw_matched_filter_snr": 9.0,
        "paper_consistency_passed": False,
        "scan_metrics_object": {"internal": True},
    }
    compact = compact_control_candidate(row)
    assert compact["rank"] == 2
    assert compact["paper_consistency_passed"] is False
    assert "scan_metrics_object" not in compact


def test_mosaic_control_artifact_separates_rank1_from_nonrank1_controls():
    artifact = json.loads((Path(__file__).parent.parent / "experiments" / "tess-tno2-sector19" / "moving-followup-mosaic-control-validation.json").read_text())
    assert artifact["schema"] == "astro-moving-followup-control-validation-v1"
    assert artifact["scan_unit"] == "mosaic"
    summary = artifact["summary"]
    assert summary["chains_scored"] == 10
    assert summary["rank1_score"] < 6.0
    assert summary["nonrank1_min_score"] > 1000.0
    assert summary["rank1_to_best_nonrank1_score_ratio"] > 200.0
    assert len(summary["nonrank1_scores"]) == 9
    assert any("not yet a calibrated global detection statistic" in row for row in artifact["limitations"])
