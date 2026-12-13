import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19"))


def test_mosaic_validation_artifact_recovers_tno2_regression_positions():
    artifact = json.loads((Path(__file__).parent.parent / "experiments" / "tess-tno2-sector19" / "moving-followup-mosaic-validation.json").read_text())
    assert artifact["schema"] == "astro-moving-followup-mosaic-validation-v1"
    assert artifact["execution"]["scan_count"] == 2
    assert artifact["execution"]["mosaic_shapes"] == {"s59": [90, 206], "s73": [128, 273]}
    assert artifact["execution"]["epsf_solver_counts"] == {"fast-normal-equations-v1": 2}
    assert artifact["execution"]["tile_counts"] == {"s59": 3, "s73": 8}
    scorecard = artifact["post_selection_chain_scorecard"]
    assert scorecard["s59"]["position_error_px"] < 0.1
    assert scorecard["s73"]["position_error_px"] < 0.1
    assert scorecard["s59"]["velocity_error_px_day"] == 0.0
    assert scorecard["s73"]["velocity_error_px_day"] <= 0.04 + 1e-12
    assert all(row["position_within_two_pixels"] for row in scorecard.values())
    assert all(row["velocity_within_one_grid_step"] for row in scorecard.values())
    assert artifact["selected_chain"]["nearest_alternative_chain_score_ratio"] > 9.0
    assert artifact["selected_chain"]["epoch_matches"]["s59"]["candidate"]["paper_consistency_passed"] is True
    assert artifact["selected_chain"]["epoch_matches"]["s73"]["candidate"]["paper_consistency_passed"] is True


def test_rectangular_plan_records_tesscut_area_limit():
    artifact = json.loads((Path(__file__).parent.parent / "experiments" / "tess-tno2-sector19" / "moving-followup-plan-tno2-rectangular-validation.json").read_text())
    assert artifact["planning_parameters"]["window_layout"] == "rectangle"
    assert artifact["epochs"]["s59"]["cutout_area_px"] == 32195
    assert artifact["epochs"]["s73"]["cutout_area_px"] == 54468
    assert artifact["epochs"]["s59"]["direct_tesscut_area_limit_exceeded"] is True
    assert artifact["epochs"]["s73"]["direct_tesscut_area_limit_exceeded"] is True
    assert artifact["epochs"]["s59"]["production_chain_position_scorecard"]["covered"] is True
    assert artifact["epochs"]["s73"]["production_chain_position_scorecard"]["covered"] is True


def test_mosaic_injection_artifact_shows_geometry_fixed_and_sensitivity_limited():
    artifact = json.loads((Path(__file__).parent.parent / "experiments" / "tess-tno2-sector19" / "moving-followup-mosaic-injection-validation.json").read_text())
    assert artifact["schema"] == "astro-moving-followup-injection-validation-v1"
    assert artifact["inputs"]["followup_scan_unit"] == "mosaic"
    flux = artifact["flux_summary"]["1.5"]
    assert flux["count"] == 20
    assert flux["geometrically_covered"] == 19
    assert flux["single_window_covered"] == 19
    assert flux["discovery_detected"] == 20
    assert flux["end_to_end_recovered"] == 2
    assert flux["failure_stage_counts"] == {"followup_geometry": 1, "followup_scan": 17, "recovered": 2}
    decomposition = flux["correct_path_scan_decomposition"]
    assert decomposition["failed_correct_path_coverage_ge0_9"] == 20
    assert decomposition["failed_correct_path_reference_seed_searched"] == 19
    assert decomposition["both_epoch_correct_detected_trials"] == 2
    assert decomposition["both_epoch_correct_detected_recovered"] == 2
    assert decomposition["both_epoch_correct_path_snr_ge10_trials"] == 8
    assert decomposition["both_epoch_correct_path_snr_ge10_recovered"] == 2
    assert decomposition["failed_low_correct_path_snr"] == 12
    assert decomposition["failed_velocity_position_confusion"] == 5
    assert decomposition["failed_edge_seed_excluded"] == 1
    assert decomposition["failed_local_peak_suppression"] == 1
    assert decomposition["failed_candidate_depth"] == 1
    assert decomposition["failed_unclassified_selection_loss"] == 0
    faint = artifact["flux_summary"]["0.8"]
    assert faint["discovery_detected"] == 3
    assert faint["end_to_end_recovered"] == 0
    assert any("fast normal-equations ePSF triage solver" in row for row in artifact["limitations"])


def test_default_injection_output_is_scan_unit_specific():
    from moving_followup_injection_validation import default_injection_output

    assert default_injection_output("tile").name == "moving-followup-injection-validation.json"
    assert default_injection_output("mosaic").name == "moving-followup-mosaic-injection-validation.json"
    alternate = Path("moving-followup-mosaic-execution-bin2p5h-manifest.json")
    assert default_injection_output("mosaic", mosaic_manifest_path=alternate).name == "moving-followup-mosaic-injection-bin2p5h-validation.json"


def test_default_mosaic_validation_output_includes_manifest_variant():
    from moving_followup_mosaic_validation import default_mosaic_validation_output

    assert default_mosaic_validation_output().name == "moving-followup-mosaic-validation.json"
    alternate = Path("moving-followup-mosaic-execution-bin2p5h-manifest.json")
    assert default_mosaic_validation_output(alternate).name == "moving-followup-mosaic-bin2p5h-validation.json"
