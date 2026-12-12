import sys
from pathlib import Path

import numpy as np
import pytest

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19"
sys.path.insert(0, str(EXPERIMENT))

import circular_opposition as co  # noqa: E402


def test_circular_opposition_round_trip():
    slope = [-2.8371026103595605, 0.011085174835683649]
    rho = 55.8
    speed = co.circular_opposition_scan_speed(rho, slope, 60.0)
    unit = np.asarray(slope) / np.linalg.norm(slope)
    velocity = unit * speed
    result = co.solve_circular_opposition(velocity[0], velocity[1], slope, 60.0)
    assert result["distance_au"] == pytest.approx(rho, abs=1e-8)
    assert result["perpendicular_speed_px_day"] == pytest.approx(0.0, abs=1e-12)


def test_circular_opposition_distance_covariance_positive():
    slope = [-2.8371026103595605, 0.011085174835683649]
    result = co.circular_opposition_distance_covariance(55.8, slope, 60.0, np.eye(2) * 0.015**2)
    assert 0.2 < result["distance_sigma_au"] < 0.6
    assert result["observer_axis_speed_sigma_px_day"] == pytest.approx(0.015)


def test_distance_grid_clips_minimum():
    grid = co.distance_grid(6.0, 2.0, coverage_sigma=3.0, sample_count=5, minimum_au=5.0)
    assert grid[0] == 5.0
    assert grid[-1] == 12.0
    assert len(grid) == 5
