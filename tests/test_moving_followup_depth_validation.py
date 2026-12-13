import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19"))

from moving_followup_depth_validation import single_failure_other_epoch_detected_trials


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


def failed_window():
    return {
        "detected_in_production_candidates": False,
        "correct_path": {"scan_selection": {"selection_loss": "velocity_position_confusion"}},
    }


def test_single_failure_upper_bound_requires_discovery_and_geometry():
    trial = {
        "trial_index": 14,
        "discovery_detected": False,
        "geometrically_possible": True,
        "epoch_correct_detection": {"s59": True, "s73": False},
        "window_scan_diagnostics": {"s73-window0": failed_window()},
    }
    assert single_failure_other_epoch_detected_trials({"trials": [trial]}) == {}
    trial["discovery_detected"] = True
    assert single_failure_other_epoch_detected_trials({"trials": [trial]}) == {"velocity_position_confusion": [14]}
    trial["geometrically_possible"] = False
    assert single_failure_other_epoch_detected_trials({"trials": [trial]}) == {}
