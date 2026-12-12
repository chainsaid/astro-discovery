import sys
from pathlib import Path

import numpy as np
import pytest

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19"
sys.path.insert(0, str(EXPERIMENT))

import tracklet_response as tr  # noqa: E402
from tracklet_response_validation import production_scan_settings, validate_fits_provenance  # noqa: E402



def test_quadratic_velocity_response_recovers_width():
    rng = np.random.default_rng(7)
    step = 0.005
    vals = np.arange(-0.1, 0.10001, step)
    vx = np.array([-2.64 + a for a in vals for b in vals])
    vy = np.array([b for a in vals for b in vals])
    dx = vx + 2.64
    dy = vy
    # peak - 0.5 H delta^2; noise_scale=1 gives sigma_x^2=1/(peak Hxx).
    peak = 12.0
    hxx, hxy, hyy = 500.0, 40.0, 300.0
    snr = peak - 0.5 * (hxx * dx**2 + 2.0 * hxy * dx * dy + hyy * dy**2)
    result = tr.quadratic_velocity_response(vx, vy, snr, noise_scale_factor=1.0)
    expected = np.linalg.inv(peak * np.array([[hxx, hxy], [hxy, hyy]]))
    np.testing.assert_allclose(result["linearized_covariance_px_day2"], expected, rtol=1e-6, atol=1e-8)
    assert result["fit_sample_count"] > 10


def test_quadratic_velocity_response_rejects_non_peak():
    vx = np.linspace(-0.1, 0.1, 21)
    vxx, vyy = np.meshgrid(vx, vx)
    snr = vxx.ravel() ** 2 + vyy.ravel() ** 2
    with pytest.raises(ValueError, match="positive quadratic"):
        tr.quadratic_velocity_response(vxx.ravel(), vyy.ravel(), snr)


def test_scan_physical_velocity_round_trip():
    raw = np.array([-2.64, 0.0])
    slope = np.array([-2.8, 0.01])
    physical = tr.physical_scan_velocity(raw, slope, 60.0, 55.0)
    np.testing.assert_allclose(tr.raw_scan_velocity(physical, slope, 60.0, 55.0), raw)


def test_quadratic_velocity_vertex_follows_fitted_gradient():
    vals = np.arange(-0.08, 0.08001, 0.005)
    vx = np.array([a for a in vals for _ in vals])
    vy = np.array([b for _ in vals for b in vals])
    dx = vx - 0.01
    dy = vy + 0.005
    snr = 10.0 - 0.5 * (600.0 * dx**2 + 500.0 * dy**2)
    result = tr.quadratic_velocity_response(vx, vy, snr, noise_scale_factor=1.0)
    assert result["peak_vx_px_day"] == pytest.approx(0.01, abs=1e-8)
    assert result["peak_vy_px_day"] == pytest.approx(-0.005, abs=1e-8)


def test_fits_provenance_rejects_hash_mismatch(tmp_path):
    path = tmp_path / "input.fits"
    path.write_bytes(b"new acquisition")
    try:
        validate_fits_provenance(path, {"fits_sha256": "0" * 64})
    except ValueError as exc:
        assert "provenance" in str(exc)
    else:
        raise AssertionError("hash mismatch was accepted")


def test_production_scan_settings_rejects_unverified_legacy_plane():
    metrics = {"search_domain": {"velocity_step_px_day": 0.04, "raw_grid_count": 123}}
    try:
        production_scan_settings(metrics)
    except ValueError as exc:
        assert "velocity_plane" in str(exc)
    else:
        raise AssertionError("ambiguous legacy velocity plane was accepted")


def test_production_scan_settings_uses_recorded_nondefaults():
    metrics = {
        "search_domain": {"velocity_step_px_day": 0.04, "raw_grid_count": 999, "velocity_plane": "oriented-parallax"},
        "epsf_solver": "fast-normal-equations-v1",
        "ephemeris_step_hours": 6.0,
        "scattered_light_rejection": {"sigma": 4.0},
    }
    settings = production_scan_settings(metrics)
    assert settings["oriented_velocity_grid"] is True
    assert settings["epsf_solver"] == "fast-normal-equations-v1"
    assert settings["ephemeris_step_hours"] == 6.0
    assert settings["background_outlier_sigma"] == 4.0


def test_tno2_tracklet_response_artifact():
    import json

    artifact = json.loads((EXPERIMENT / "tracklet-response-tno2-validation.json").read_text())
    assert artifact["schema"] == "tno2-tracklet-response-validation-v1"
    assert artifact["detection"]["rank"] == 1
    sigma = artifact["velocity_response"]["linearized_sigma_px_day"]
    assert 0.005 < sigma[0] < 0.04
    assert 0.005 < sigma[1] < 0.04
    fixed_peak = artifact["fixed_physical_distance_profile"]["peak"]
    assert abs(fixed_peak["rho_au"] - artifact["fixed_physical_distance_profile"]["inferred_circular_rho_au"]) <= 6.0
    marginalized_peak = artifact["scan_marginalized_distance_profile"]["peak"]
    assert marginalized_peak["rho_au"] == max(row["rho_au"] for row in artifact["scan_marginalized_distance_profile"]["rows"])
    assert artifact["interpretation"]["standalone_single_sector_distance_estimate_is_not_established"] is True
    sensitivity = artifact["velocity_response"]["fit_radius_sensitivity"]
    assert len(sensitivity) == 2
    assert all("linearized_sigma_px_day" in row for row in sensitivity)
    assert max(max(row["linearized_sigma_px_day"]) for row in sensitivity) < 0.025
