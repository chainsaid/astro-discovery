import sys
from pathlib import Path

import numpy as np
import pytest

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19"
sys.path.insert(0, str(EXPERIMENT))

import moving_followup_plan as plan  # noqa: E402
from moving_followup_plan_validation import validate_response_scan_lineage  # noqa: E402


def test_tile_centers_cover_wide_interval():
    centers = plan.tile_centers_1d(0.0, 2.1, 1.0)
    assert centers[0] - 0.5 <= 0.0
    assert centers[-1] + 0.5 >= 2.1
    assert len(centers) == 3


def test_plan_windows_cover_input_points_and_radius():
    points = [
        {"ra_deg": 100.0, "dec_deg": 20.0},
        {"ra_deg": 100.8, "dec_deg": 20.2},
    ]
    result = plan.plan_tangent_windows(points, 0.1, 0.5, 100.4, 20.1)
    assert len(result["windows"]) >= 2
    for point in points:
        assert any(plan.window_contains(window, point["ra_deg"], point["dec_deg"]) for window in result["windows"])
    for xi in result["inflated_bounds_deg"]["xi"]:
        for eta in result["inflated_bounds_deg"]["eta"]:
            ra, dec = plan.inverse_tangent_offsets(xi, eta, result["reference_ra_deg"], result["reference_dec_deg"])
            assert any(plan.window_contains(window, ra, dec) for window in result["windows"])


def test_velocity_radius_positive_definite():
    radius = plan.velocity_envelope_radius_deg(np.eye(2) * 0.015**2, 0.005, 1000.0, coverage_sigma=2.0)
    assert radius == pytest.approx(0.15)


def test_followup_response_scan_lineage_rejects_stale_response(tmp_path):
    import hashlib

    scan = tmp_path / "scan.json"
    scan.write_bytes(b"current scan")
    stale = {"scan_metrics_sha256": "0" * 64}
    try:
        validate_response_scan_lineage(stale, scan)
    except ValueError as exc:
        assert "scan-metrics hash" in str(exc)
    else:
        raise AssertionError("stale tracklet response was accepted")
    current = {"scan_metrics_sha256": hashlib.sha256(b"current scan").hexdigest()}
    assert validate_response_scan_lineage(current, scan) == current["scan_metrics_sha256"]


def test_tno2_moving_followup_plan_artifact():
    import json

    artifact = json.loads((EXPERIMENT / "moving-followup-plan-tno2-validation.json").read_text())
    assert artifact["schema"] == "tno2-moving-followup-plan-validation-v1"
    distance = artifact["circular_opposition_distance"]
    assert 54.0 < distance["distance_au"] < 58.0
    assert 0.1 < distance["linearized_distance_response"]["distance_sigma_au"] < 0.8
    assert artifact["epochs"]["s59"]["production_chain_position_scorecard"]["covered"] is True
    assert artifact["epochs"]["s73"]["production_chain_position_scorecard"]["covered"] is True
    assert artifact["epochs"]["s59"]["production_chain_position_scorecard"]["maximum_edge_distance_deg"] > 0.0
    assert artifact["epochs"]["s73"]["production_chain_position_scorecard"]["maximum_edge_distance_deg"] > 0.0
    assert len(artifact["epochs"]["s59"]["windows"]) < 10
    assert len(artifact["epochs"]["s73"]["windows"]) <= 10


def test_plan_search_aware_rectangle_includes_rotation_and_scan_margin():
    points = [{"ra_deg": 100.0, "dec_deg": 20.0}, {"ra_deg": 100.5, "dec_deg": 20.2}]
    result = plan.plan_tangent_rectangle(
        points, 0.1, 0.005, 100.25, 20.1,
        scan_margin_px=8, edge_padding_px=1, rotation_guard_deg=10.0,
    )
    assert result["layout"] == "search-aware-rectangle"
    assert len(result["windows"]) == 1
    window = result["windows"][0]
    assert window["width_px"] > 2 * 8
    assert window["height_px"] > 2 * 8
    assert window["width_deg"] == pytest.approx(window["width_px"] * 0.005)
    for point in points:
        assert plan.window_contains(window, point["ra_deg"], point["dec_deg"])
    xi_bounds = result["inflated_bounds_deg"]["xi"]
    eta_bounds = result["inflated_bounds_deg"]["eta"]
    center_x = 0.5 * sum(xi_bounds)
    center_y = 0.5 * sum(eta_bounds)
    assert window["center_xi_deg"] == pytest.approx(center_x)
    assert window["center_eta_deg"] == pytest.approx(center_y)
    half_x = 0.5 * window["width_deg"]
    half_y = 0.5 * window["height_deg"]
    assert half_x - abs(center_x - xi_bounds[0]) > 8 * 0.005
    assert half_y - abs(center_y - eta_bounds[0]) > 8 * 0.005


def test_default_plan_output_does_not_overwrite_tile_benchmark():
    from moving_followup_plan_validation import default_plan_output

    assert default_plan_output("exp", "tile").name == "moving-followup-plan-tno2-validation.json"
    assert default_plan_output("exp", "rectangle").name == "moving-followup-plan-tno2-rectangle-validation.json"
