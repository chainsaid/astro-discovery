import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "experiments" / "tess-tno2-sector19"))
import moving_followup_injection_validation as harness  # noqa: E402
from orbit_fit import unit_vector  # noqa: E402


def test_uncalibrated_candidate_rows_preserve_scan_order_and_schema():
    summary = {"clustered_candidates": [
        {"rank": 2, "x": 4, "y": 5, "vx": -2.0, "vy": 0.5, "raw_matched_filter_snr": 8.0},
        {"rank": 1, "x": 1, "y": 2, "vx": -2.5, "vy": 0.0, "raw_matched_filter_snr": 10.0},
    ]}
    rows = harness.uncalibrated_candidate_rows(summary)
    assert [row["rank"] for row in rows] == [2, 1]
    assert rows[0]["paper_consistency"] is None
    assert rows[0]["paper_consistency_passed"] is False
    assert rows[1]["raw_matched_filter_snr"] == 10.0
    limited = harness.uncalibrated_candidate_rows(summary, limit=1)
    assert [row["rank"] for row in limited] == [2]


def test_center_positive_mask_uses_subpixel_inverse_variance():
    inverse_variance = np.ones((2, 4, 4), dtype=float)
    positive = harness.center_positive_mask(
        inverse_variance, [0.5, 3.2, -0.1], [0.5, 3.2, 0.5], (4, 4),
    )
    assert positive.tolist() == [True, False, False]
    inverse_variance[0, :, :] = 0.0
    positive = harness.center_positive_mask(
        inverse_variance, [0.5, 0.5], [0.5, 0.5], (4, 4),
    )
    assert positive.tolist() == [False, True]


class ZeroEphemeris:
    def position_equatorial(self, jd):
        return np.zeros(3, dtype=float)


class LinearWcs:
    def world_to_pixel_values(self, ra, dec):
        return np.asarray(ra) * 2.0, np.asarray(dec) * 2.0


def test_physical_track_centers_reproduce_reference_direction_without_observer_parallax():
    direction = unit_vector(10.0, 20.0)
    position = direction * 50.0
    velocity = np.array([0.0, 0.001, 0.0])
    state_vector = np.concatenate([position, velocity])
    track = {
        "reference_epoch_btjd": 100.0,
        "_orbit_dense": lambda dt: state_vector,
    }
    state = {
        "tm": np.array([100.0]),
        "tess_ephemeris": ZeroEphemeris(),
        "wcs": LinearWcs(),
    }
    centers_x, centers_y = harness.physical_track_centers(state, track)
    assert centers_x[0] == pytest.approx(20.0)
    assert centers_y[0] == pytest.approx(40.0)


def test_propagate_physical_at_epoch_matches_reference_direction():
    direction = unit_vector(10.0, 20.0)
    state_vector = np.concatenate([direction * 50.0, np.zeros(3)])
    track = {
        "reference_epoch_btjd": 100.0,
        "_orbit_dense": lambda dt: state_vector,
    }
    state = {"tess_ephemeris": ZeroEphemeris(), "wcs": LinearWcs()}
    prediction = harness.propagate_physical_at_epoch(track, state, 100.0)
    assert prediction["x"] == pytest.approx(20.0)
    assert prediction["y"] == pytest.approx(40.0)
    assert prediction["ra_deg"] == pytest.approx(10.0)
    assert prediction["dec_deg"] == pytest.approx(20.0)


def test_matched_path_value_interpolates_single_frame():
    numerator = np.ones((1, 4, 4), dtype=float)
    inverse_variance = np.ones((1, 4, 4), dtype=float)
    context = {
        "tau": np.array([0.0]),
        "vxs": np.array([-2.0]),
        "vys": np.array([0.0]),
        "dx_offsets": np.zeros((1, 1)),
        "dy_offsets": np.zeros((1, 1)),
    }
    value = harness.matched_path_value(
        numerator, inverse_variance, np.array([1.0]), context, 1.0, 1.0, -2.0, 0.0,
    )
    assert value["raw_matched_filter_snr"] == pytest.approx(1.0)
    assert value["coverage_fraction"] == pytest.approx(1.0)
    outside = harness.matched_path_value(
        numerator, inverse_variance, np.array([1.0]), context, -1.0, 1.0, -2.0, 0.0,
    )
    assert outside["coverage_fraction"] == 0.0
    assert outside["raw_matched_filter_snr"] is None


def test_moving_followup_injection_validation_artifact_regression():
    import json

    artifact = json.loads(
        (Path(__file__).parent.parent / "experiments" / "tess-tno2-sector19" / "moving-followup-injection-validation.json").read_text()
    )
    assert artifact["schema"] == "astro-moving-followup-injection-validation-v1"
    assert artifact["trials"] == 20
    assert set(artifact["flux_summary"]) == {"0.8", "1.5"}
    faint = artifact["flux_summary"]["0.8"]
    strong = artifact["flux_summary"]["1.5"]
    assert faint["discovery_detected"] == 3
    assert faint["end_to_end_recovered"] == 0
    assert strong["discovery_detected"] == 20
    assert strong["geometrically_covered"] == 19
    assert strong["single_window_covered"] == 5
    assert strong["end_to_end_recovered"] == 2
    assert strong["end_to_end_position_recovered"] == 3
    assert strong["failure_stage_counts"] == {
        "followup_geometry": 1,
        "followup_scan": 14,
        "followup_velocity_measurement": 3,
        "recovered": 2,
    }
    assert len(artifact["inputs"]["plan_sha256"]) == 64
    assert len(artifact["inputs"]["manifest_sha256"]) == 64


def test_best_position_match_is_velocity_independent():
    rows = [
        {"rank": 1, "x": 10.5, "y": 20.5, "vx": 9.0, "vy": 9.0},
        {"rank": 2, "x": 30.0, "y": 30.0, "vx": -2.0, "vy": 0.0},
    ]
    match = harness.best_position_match(rows, {"x": 10.0, "y": 20.0, "vx": -2.0, "vy": 0.0})
    assert match["rank"] == 1
    assert match["position_error_px"] == pytest.approx(np.hypot(0.5, 0.5))
    assert harness.best_position_match(rows, {"x": 15.0, "y": 20.0, "vx": -2.0, "vy": 0.0}) is None


def test_moving_followup_injection_artifact_documents_coverage_dominant_scan_failures():
    import json

    artifact = json.loads(
        (Path(__file__).parent.parent / "experiments" / "tess-tno2-sector19" / "moving-followup-injection-validation.json").read_text()
    )
    strong = next(row for row in artifact["fluxes"] if row["flux"] == 1.5)
    failed_epochs = []
    for trial in strong["trials"]:
        if trial["failure_stage"] != "followup_scan":
            continue
        for epoch_label in ("s59", "s73"):
            if trial["epoch_position_detection"][epoch_label]:
                continue
            rows = [
                row for row in trial["epoch_correct_path_summary"][epoch_label].values()
                if row["raw_matched_filter_snr"] is not None
            ]
            if rows:
                failed_epochs.append(max(rows, key=lambda row: row["raw_matched_filter_snr"]))
    high_snr = [row for row in failed_epochs if row["raw_matched_filter_snr"] >= 10.0]
    split_high_snr = [row for row in high_snr if row["coverage"] < 0.9]
    searchable_split_high_snr = [row for row in split_high_snr if row["reference_seed_searched"]]
    unsearched_high_snr = [row for row in high_snr if not row["reference_seed_searched"]]
    unsearched_split_high_snr = [row for row in unsearched_high_snr if row["coverage"] < 0.9]
    unsearched_covered_high_snr = [row for row in unsearched_high_snr if row["coverage"] >= 0.9]
    assert len(failed_epochs) == 16
    assert len(high_snr) == 15
    assert len(split_high_snr) == 13
    assert len(searchable_split_high_snr) == 10
    assert len(unsearched_high_snr) == 5
    assert len(unsearched_split_high_snr) == 3
    assert len(unsearched_covered_high_snr) == 2
    edge_only_counts = []
    positive_counts = []
    for trial in strong["trials"]:
        positive_counts.append(sum(len(rows) for rows in trial["positive_windows"].values()))
        edge_only_counts.append(
            sum(len(rows) for rows in trial["injected_scan_windows"].values())
            - sum(len(rows) for rows in trial["positive_windows"].values())
        )
    assert sum(edge_only_counts) == 6
    assert sum(positive_counts) == 117


def test_validate_manifest_scan_row_rejects_stale_scan_metrics(tmp_path):
    metrics = tmp_path / "metrics.json"
    metrics.write_text("{}")
    row = {"scan_metrics_sha256": harness.sha256_file(metrics)}
    assert harness.validate_manifest_scan_row(row, metrics) == row["scan_metrics_sha256"]
    row["scan_metrics_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="does not match manifest"):
        harness.validate_manifest_scan_row(row, metrics)


def test_scan_reference_seed_uses_integer_scan_margin():
    state = {"raw_flux": np.zeros((1, 85, 100)), "settings": {"margin": 8}}
    assert harness.scan_reference_seed(state, 8.0, 8.0)["searched"] is True
    assert harness.scan_reference_seed(state, 7.9, 8.0)["searched"] is True
    assert harness.scan_reference_seed(state, 7.4, 8.0)["searched"] is False
    assert harness.scan_reference_seed(state, 91.0, 8.0)["searched"] is True
    assert harness.scan_reference_seed(state, 92.0, 8.0)["searched"] is False


def test_injection_peak_flux_detects_edge_deposition():
    inside = harness.injection_peak_flux((8, 8), [0.2], [4.0], 1.5)
    far = harness.injection_peak_flux((8, 8), [-20.0], [4.0], 1.5)
    assert inside > 1e-6
    assert far < 1e-12


def test_custom_injection_manifest_rejects_a_different_plan(tmp_path):
    plan = tmp_path / "new-plan.json"
    plan.write_text("{}")
    manifest = tmp_path / "old-manifest.json"
    manifest.write_text('{"plan_sha256":"stale"}')
    with pytest.raises(ValueError, match="does not match the current plan"):
        harness.load_states(plan, manifest)
