import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19"))

from moving_followup_solver_validation import array_comparison


def test_array_comparison_streams_values_and_nan_masks():
    first = np.arange(12, dtype=float).reshape(3, 4)
    second = first.copy()
    first[1, 2] = np.nan
    second[1, 2] = np.nan
    second[0, 1] += 2.0
    result = array_comparison(first, second, chunk_size=3)
    assert result["shape"] == [3, 4]
    assert result["max_abs_diff"] == 2.0
    assert result["mean_abs_diff"] == 2.0 / 11.0
    assert result["exact_or_both_nan_fraction"] == 11.0 / 12.0
    assert result["nan_mask_equal"]


def test_committed_solver_validation_records_equal_regression_outputs():
    path = Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19" / "moving-followup-mosaic-solver-validation.json"
    payload = json.loads(path.read_text())
    assert payload["schema"] == "astro-moving-followup-mosaic-solver-validation-v1"
    assert payload["summary"]["all_mosaic_pixel_content_equal"]
    assert payload["summary"]["all_scan_candidate_lists_equal"]
    assert payload["summary"]["strict_injection_end_to_end_equals_fast"]
    assert payload["summary"]["strict_injection_recovery_mask_equal"]
    assert payload["injection"]["fast_end_to_end_recovered"] == 2
    assert payload["injection"]["strict_end_to_end_recovered"] == 2
    assert payload["injection"]["correct_path_scan_decomposition_equal"]
    assert payload["injection"]["trial_index_sets_equal"]
    assert payload["injection"]["window_selection_loss_differences"] == 0
    assert payload["summary"]["max_residual_diff_over_median_abs_residual"] < 1e-5
