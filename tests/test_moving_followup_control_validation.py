import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "experiments" / "tess-tno2-sector19"))

import moving_followup_control_validation as control_validation  # noqa: E402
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


def test_tile_control_inputs_pass_plan_and_unpack_execution_loader(monkeypatch):
    calls = []

    def fake_loader(manifest, plan, tangent_reference):
        calls.append((manifest, plan, tangent_reference))
        return {"artifact_type": "execution"}, {"s59": []}, {"s59": {}}, {"s59": None}, {"s59": []}, {"s59": 0}, []

    monkeypatch.setattr(control_validation, "load_execution_candidates", fake_loader)
    result = control_validation.load_control_inputs("tile")
    assert len(calls) == 1
    assert calls[0][1]["rho_grid_au"]
    assert result[1]["artifact_type"] == "execution"
    assert result[2] == {"s59": []}


def test_default_control_output_is_scan_unit_specific():
    assert control_validation.default_control_output("tile").name == "moving-followup-tile-control-validation.json"
    assert control_validation.default_control_output("mosaic").name == "moving-followup-mosaic-control-validation.json"
    alternate = Path("moving-followup-mosaic-execution-bin2p5h-manifest.json")
    assert control_validation.default_control_output("mosaic", mosaic_manifest_path=alternate).name == "moving-followup-mosaic-control-bin2p5h-validation.json"
    strict = Path("moving-followup-mosaic-execution-strict/moving-followup-mosaic-execution-manifest.json")
    assert control_validation.default_control_output("mosaic", mosaic_manifest_path=strict).name == "moving-followup-mosaic-control-strict-validation.json"


def test_mosaic_control_inputs_use_supplied_manifest_paths(monkeypatch, tmp_path):
    mosaic_manifest = tmp_path / "alternate.json"
    source_manifest = tmp_path / "source.json"
    mosaic_manifest.write_text(json.dumps({"artifact_type": "mosaic"}))
    source_manifest.write_text(json.dumps({"plan_sha256": "unused"}))
    calls = []

    def fake_loader(manifest_path, source_path, tangent_reference):
        calls.append((manifest_path, source_path))
        return {"artifact_type": "mosaic"}, {"s59": []}, {"s59": {}}, {"s59": None}, {"s59": []}, [], {}, {}

    monkeypatch.setattr(control_validation, "validate_mosaic_plan_lineage", lambda plan, source: "plan-hash")
    monkeypatch.setattr(control_validation, "load_mosaic_candidates", fake_loader)
    result = control_validation.load_control_inputs(
        "mosaic", mosaic_manifest_path=mosaic_manifest, source_manifest_path=source_manifest,
    )
    assert calls == [(mosaic_manifest, source_manifest)]
    assert result[7]["manifest_sha256"] != result[7]["source_manifest_sha256"]
