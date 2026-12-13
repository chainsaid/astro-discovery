import json
import sys
from unittest import mock

import pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19"))

from moving_followup_batch import (
    BATCH_DEFAULT_SCAN_ARGS,
    internal_error_outcome,
    outcome_from_payload,
    parse_ranks,
    production_candidate_ranks,
    run_candidate_batch,
    select_candidate_ranks,
)


def scan_rows(ranks):
    return {"post_selection_consistency_filtered_candidates": [{"rank": rank} for rank in ranks]}


def test_select_candidate_ranks_uses_production_order_and_limits():
    ranks = production_candidate_ranks(scan_rows([3, 1, 2, 1]))
    assert ranks == [1, 2, 3]
    assert select_candidate_ranks(scan_rows([3, 1, 2]), max_candidates=2) == [1, 2]
    assert select_candidate_ranks(scan_rows([1, 2]), requested=[2, 1]) == [2, 1]
    try:
        select_candidate_ranks(scan_rows([1]), requested=[2])
    except ValueError as exc:
        assert "unavailable" in str(exc)
    else:
        raise AssertionError("missing production rank accepted")


def test_parse_ranks():
    assert parse_ranks("1,3,2") == [1, 3, 2]
    assert parse_ranks("") is None


def test_outcome_from_payload_is_compact_and_explicit(tmp_path):
    payload = {
        "inputs": {"candidate_rank": 2},
        "chain_outcome": {"status": "cost_skipped", "reason": "window_count 12 exceeds limit 10"},
        "selected_chain": None,
        "execution": {
            "acquisition_cost": {"window_count": 12, "requested_pixels_per_cadence": 86700},
            "acquisition_cache_hit": False,
            "mosaic_cache_hit": False,
        },
    }
    row = outcome_from_payload(payload, tmp_path / "validation.json")
    assert row["status"] == "cost_skipped"
    assert row["score"] is None
    assert row["window_count"] == 12
    assert row["requested_pixels_per_cadence"] == 86700


def test_batch_preserves_candidate_outcomes_and_isolates_errors(tmp_path):
    scan = tmp_path / "scan.json"
    fits = tmp_path / "cutout.fits"
    scan.write_text(json.dumps(scan_rows([1, 2, 3])))
    fits.write_text("fits")
    calls = []

    def fake_run(**kwargs):
        rank = kwargs["candidate_rank"]
        calls.append(rank)
        if rank == 2:
            raise RuntimeError("acquisition failed")
        status = "linked" if rank == 1 else "cost_skipped"
        validation = kwargs["output_root"] / "moving-followup-closed-loop-validation.json"
        validation.parent.mkdir(parents=True, exist_ok=True)
        validation.write_text(json.dumps({"candidate_rank": rank, "status": status}))
        return {
            "inputs": {"candidate_rank": rank},
            "chain_outcome": {"status": status, "reason": None if status == "linked" else "cost"},
            "selected_chain": {"score": 1.5, "distance_au": 55.0, "nearest_alternative_chain_score_ratio": 4.0} if status == "linked" else None,
            "execution": {
                "acquisition_cost": {"window_count": 3, "requested_pixels_per_cadence": 21675},
                "acquisition_cache_hit": True,
                "mosaic_cache_hit": True,
            },
        }

    with mock.patch("moving_followup_batch.run_closed_loop", side_effect=fake_run):
        payload = run_candidate_batch(
            output_root=tmp_path / "batch", discovery_scan_path=scan, discovery_fits_path=fits,
            target_epochs={"s59": {"sector": 59, "reference_epoch_btjd": 2400.0}},
            max_candidates=3,
        )
    assert calls == [1, 2, 3]
    assert "--oriented-velocity-grid" in BATCH_DEFAULT_SCAN_ARGS
    assert payload["policy"]["scan_args"] == BATCH_DEFAULT_SCAN_ARGS
    assert payload["status_counts"] == {"linked": 1, "internal_error": 1, "cost_skipped": 1}
    assert [row["candidate_rank"] for row in payload["outcomes"]] == [1, 2, 3]
    assert payload["outcomes"][1]["status"] == "internal_error"
    assert "acquisition failed" in payload["outcomes"][1]["reason"]
    rank1_path = Path(payload["outcomes"][0]["validation_path"])
    assert rank1_path.name.startswith("moving-followup-closed-loop-validation-")
    assert json.loads((tmp_path / "batch" / rank1_path).read_text())["candidate_rank"] == 1
    artifact = tmp_path / "batch" / "moving-followup-candidate-batch.json"
    assert json.loads(artifact.read_text())["status_counts"] == payload["status_counts"]


def test_internal_error_outcome_is_explicit():
    row = internal_error_outcome(4, ValueError("bad input"))
    assert row["candidate_rank"] == 4
    assert row["status"] == "internal_error"
    assert row["reason"] == "ValueError: bad input"


def test_batch_rejects_nonpositive_limits_and_implicit_custom_targets(tmp_path):
    scan = tmp_path / "scan.json"
    fits = tmp_path / "cutout.fits"
    scan.write_text(json.dumps(scan_rows([1])))
    fits.write_text("fits")
    with pytest.raises(ValueError, match="max_candidates"):
        run_candidate_batch(output_root=tmp_path / "a", discovery_scan_path=scan, discovery_fits_path=fits,
                            target_epochs={"s59": {"sector": 59, "reference_epoch_btjd": 2400.0}},
                            max_candidates=0)
    with pytest.raises(ValueError, match="max_windows"):
        run_candidate_batch(output_root=tmp_path / "b", discovery_scan_path=scan, discovery_fits_path=fits,
                            target_epochs={"s59": {"sector": 59, "reference_epoch_btjd": 2400.0}},
                            max_windows=0)
    with pytest.raises(ValueError, match="explicit target epochs"):
        run_candidate_batch(output_root=tmp_path / "c", discovery_scan_path=scan, discovery_fits_path=fits,
                            max_candidates=1)
