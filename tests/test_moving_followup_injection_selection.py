import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19"))

from moving_followup_injection_validation import correct_path_scan_decomposition, correct_path_scan_selection


def context():
    return {
        "vxs": np.array([1.0, 2.0, 3.0]),
        "vys": np.array([0.0, 0.0, 0.0]),
        "domain": np.ones(3, dtype=bool),
    }


def correct_path(snr=11.0, coverage=1.0, searched=True):
    return {
        "raw_matched_filter_snr": snr,
        "coverage_fraction": coverage,
        "reference_seed_searched": searched,
    }


def scan_row(snr, x, y):
    return [snr, x, y, 1.0, 1.0, 1.0]


def selection(scan, expected=None, path=None):
    return correct_path_scan_selection(
        path or correct_path(), np.asarray(scan, dtype=float), context(),
        expected or {"x": 20.2, "y": 20.1, "vx": 2.0, "vy": 0.0},
        noise_scale_factor=1.0, max_candidates=2,
    )


def test_scan_selection_classifies_candidate_depth_after_position_clustering():
    scan = [
        scan_row(20.0, 0, 0),
        scan_row(11.0, 20, 20),
        scan_row(19.0, 10, 0),
    ]
    # Two distinct higher-position clusters put the correct row beyond depth two.
    assert selection(scan)["selection_loss"] == "candidate_depth"


def test_scan_selection_classifies_local_peak_suppression_before_depth():
    scan = [
        scan_row(20.0, 20, 20),
        scan_row(11.0, 21, 20),
        scan_row(19.0, 10, 0),
    ]
    result = selection(scan)
    assert result["selection_loss"] == "local_peak_suppression"
    assert result["suppressing_candidate"]["x"] == 20
    assert result["scan_velocity_row"]["velocity_rank"] == 3


def test_scan_selection_classifies_velocity_position_confusion():
    scan = [
        scan_row(20.0, 0, 0),
        scan_row(11.0, 50, 20),
        scan_row(19.0, 10, 0),
    ]
    assert selection(scan)["selection_loss"] == "velocity_position_confusion"


def test_scan_selection_edge_coverage_and_low_snr_precedence():
    scan = [scan_row(20.0, 0, 0), scan_row(11.0, 20, 20), scan_row(19.0, 10, 0)]
    assert selection(scan, path=correct_path(searched=False))["selection_loss"] == "edge_seed_excluded"
    assert selection(scan, path=correct_path(coverage=0.5))["selection_loss"] == "insufficient_coverage"
    assert selection(scan, path=correct_path(snr=8.0))["selection_loss"] == "low_correct_path_snr"


def test_correct_path_decomposition_counts_selection_losses_and_trials():
    diagnostic = {
        "detected_in_production_candidates": False,
        "correct_path": {
            "raw_matched_filter_snr": 11.0,
            "coverage_fraction": 1.0,
            "reference_seed_searched": True,
            "scan_selection": {"selection_loss": "candidate_depth"},
        },
    }
    counts = correct_path_scan_decomposition([{
        "end_to_end_recovered": False,
        "window_scan_diagnostics": {"s59": diagnostic},
    }])
    assert counts["failed_candidate_depth"] == 1
    assert counts["candidate_depth_limited_trials"] == 1
    assert counts["failed_correct_path_snr_ge10_coverage_ge0_9_searched"] == 1
