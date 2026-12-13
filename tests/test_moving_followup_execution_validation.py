import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "experiments" / "tess-tno2-sector19"))
from moving_followup_execution_validation import public_candidate  # noqa: E402


def test_public_candidate_strips_internal_objects():
    row = {
        "rank": 1,
        "x": 2,
        "y": 3,
        "vx": -1.0,
        "vy": 0.2,
        "raw_matched_filter_snr": 8.0,
        "ra_deg": 10.0,
        "dec_deg": 20.0,
        "epoch_label": "s59",
        "window_index": 0,
        "duplicate_member_count": 2,
        "scan_metrics_object": {"large": True},
        "wcs_object": object(),
    }
    public = public_candidate(row)
    assert public["rank"] == 1
    assert public["duplicate_member_count"] == 2
    assert "scan_metrics_object" not in public
    assert "wcs_object" not in public


def test_execution_validation_artifact_recovers_tno2_chain():
    import json

    artifact = json.loads((Path(__file__).parent.parent / "experiments" / "tess-tno2-sector19" / "moving-followup-execution-validation.json").read_text())
    assert artifact["schema"] == "astro-moving-followup-execution-validation-v1"
    assert artifact["execution"]["scan_count"] == 11
    assert artifact["execution"]["epsf_solver_counts"] == {"rank-revealing-gelsy": 11}
    assert "--no-time-controls" in artifact["execution"]["scan_args"]
    assert artifact["execution"]["window_counts"] == {"s59": 3, "s73": 8}
    assert artifact["execution"]["deduplicated_candidate_counts"] == {"s59": 30, "s73": 74}
    matches = artifact["selected_chain"]["epoch_matches"]
    assert matches["s59"]["candidate"]["rank"] == 5
    assert matches["s59"]["candidate"]["paper_consistency_passed"] is True
    assert matches["s73"]["candidate"]["rank"] == 2
    assert matches["s73"]["candidate"]["paper_consistency_passed"] is False
    assert artifact["selected_chain"]["alternative_candidate_score_ratio"] > 4.0
    scorecard = artifact["post_selection_chain_scorecard"]
    assert scorecard["s59"]["position_error_px"] < 0.05
    assert scorecard["s73"]["position_error_px"] < 0.05
    assert scorecard["s59"]["velocity_error_px_day"] == 0.0
    assert scorecard["s73"]["velocity_error_px_day"] == 0.0
