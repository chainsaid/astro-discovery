import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19"))

from moving_followup_solver_validation import (
    array_comparison,
    validate_injection_execution_binding,
    validate_injection_identity,
    validate_trial_identity,
)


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


def injection_artifact(seed=23, manifest_sha256="a" * 64):
    return {
        "seed": seed,
        "trials": 2,
        "position_sigma_px": 5.0,
        "velocity_sigma_px_day": 0.02,
        "inputs": {
            "plan_sha256": "p",
            "source_manifest_sha256": "s",
            "discovery_scan_sha256": "d",
            "manifest_sha256": manifest_sha256,
        },
    }


def test_injection_identity_rejects_different_population_inputs():
    fast = injection_artifact(seed=23)
    strict = injection_artifact(seed=24)
    with pytest.raises(ValueError, match="population seed"):
        validate_injection_identity(fast, strict)


def test_trial_identity_rejects_same_index_different_track():
    fast_trials = {0: {"distance_au": 50.0, "discovery_injection": {"x": 1.0}}}
    strict_trials = {0: {"distance_au": 51.0, "discovery_injection": {"x": 1.0}}}
    with pytest.raises(ValueError, match="different physical trials"):
        validate_trial_identity(fast_trials, strict_trials)
    validate_trial_identity(fast_trials, {0: dict(fast_trials[0])})


def test_injection_execution_binding_rejects_wrong_manifest(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    artifact = injection_artifact(manifest_sha256="0" * 64)
    with pytest.raises(ValueError, match="not bound"):
        validate_injection_execution_binding(artifact, manifest, "strict")
