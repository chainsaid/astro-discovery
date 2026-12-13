import json
from pathlib import Path


def test_mosaic_depth_validation_artifact_decomposes_selection_losses():
    artifact = json.loads((Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19" / "moving-followup-mosaic-depth-validation.json").read_text())
    assert artifact["schema"] == "astro-moving-followup-mosaic-depth-validation-v1"
    failed = artifact["failed_correct_paths"]
    assert failed["count"] == 20
    assert failed["selection_loss_counts"] == {
        "candidate_depth": 1,
        "edge_seed_excluded": 1,
        "local_peak_suppression": 1,
        "low_correct_path_snr": 12,
        "velocity_position_confusion": 5,
    }
    assert failed["selection_loss_partition_sum"] == 20
    assert failed["unclassified_selection_losses"] == 0
    assert failed["scan_row_position_mismatches"] == 18
    assert failed["correct_below_same_velocity_peak"] == 17
    assert failed["low_correct_path_snr_below_same_velocity_peak"] == 12
    assert failed["high_correct_path_snr_below_same_velocity_peak"] == 5
    assert artifact["high_snr_failure_subset"] == {
        "count": 8,
        "selection_loss_counts": {
            "candidate_depth": 1,
            "edge_seed_excluded": 1,
            "local_peak_suppression": 1,
            "velocity_position_confusion": 5,
        },
    }
    assert artifact["single_fix_upper_bounds"]["candidate_depth_trials"] == 1
    assert artifact["single_fix_upper_bounds"]["edge_margin_trials"] == 1
    assert artifact["single_fix_upper_bounds"]["local_peak_suppression_trials"] == 0
    assert artifact["single_fix_upper_bounds"]["velocity_position_confusion_trials"] == 3
    assert len(artifact["inputs"]["injection_artifact_sha256"]) == 64
