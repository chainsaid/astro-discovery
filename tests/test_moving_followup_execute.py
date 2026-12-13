import hashlib
import json
import sys

import pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "experiments" / "tess-tno2-sector19"))
import moving_followup_execute as execution  # noqa: E402


def test_scan_command_uses_window_local_inputs(tmp_path):
    command = execution.scan_command(
        Path("/exp/matched_filter_scan.py"), "/python", Path("/x/cutout.fits"), Path("/x"), Path("/x/scan"),
        extra_args=["--epsf-solver", "fast-normal-equations-v1"],
    )
    assert command[:3] == ["/python", "/exp/matched_filter_scan.py", "/x/cutout.fits"]
    assert str(Path("/x/scan")) in command
    assert command[-2:] == ["--epsf-solver", "fast-normal-equations-v1"]


def test_manifest_is_compact_and_plan_bound(tmp_path):
    plan = tmp_path / "plan.json"
    plan.write_bytes(b"plan bytes")
    path = tmp_path / "manifest.json"
    manifest = execution.write_execution_manifest(hashlib.sha256(plan.read_bytes()).hexdigest(), tmp_path, [], [], ["--no-time-controls"], path)
    assert manifest["artifact_type"] == "moving-followup-execution"
    assert manifest["plan_sha256"] == hashlib.sha256(b"plan bytes").hexdigest()
    assert len(path.read_text().splitlines()) == 1


def test_window_directory_is_deterministic(tmp_path):
    first = execution.window_directory(tmp_path, "s59", 3)
    second = execution.window_directory(tmp_path, "s59", 3)
    assert first == second
    assert first.name == "s59-window3"


def test_acquisition_match_rejects_changed_window(tmp_path):
    fits = tmp_path / "cutout.fits"
    fits.write_bytes(b"fits")
    inputs = {"ra_deg": 1.0, "dec_deg": 2.0, "size_px": 85, "epoch_label": "s59", "window_index": 0}
    sidecar = tmp_path / "acquisition.json"
    execution.write_acquisition_sidecar(inputs, 59, fits, sidecar)
    assert execution.acquisition_matches(sidecar, inputs, 59, fits)
    moved = dict(inputs, ra_deg=1.1)
    assert not execution.acquisition_matches(sidecar, moved, 59, fits)


def test_parse_sectors():
    assert execution.parse_sectors(["s59=59", "s73=73"]) == {"s59": 59, "s73": 73}


def test_scan_execution_match_rejects_changed_args(tmp_path):
    script = tmp_path / "matched_filter_scan.py"
    script.write_bytes(b"script")
    metrics = tmp_path / "metrics.json"
    metrics.write_bytes(b"metrics")
    sidecar = tmp_path / "scan-execution.json"
    execution.write_scan_sidecar(script, "f" * 64, ["--no-time-controls"], metrics, sidecar)
    assert execution.scan_execution_matches(sidecar, script, "f" * 64, ["--no-time-controls"], metrics)
    assert not execution.scan_execution_matches(sidecar, script, "f" * 64, [], metrics)


def test_epoch_cutout_shape_rectangular_and_scalar():
    assert execution.epoch_cutout_shape({"cutout_width_px": 155, "cutout_height_px": 87}) == [87, 155]
    assert execution.epoch_cutout_shape({"cutout_size_px": 85}) == [85, 85]
    assert execution.normalize_cutout_shape((85, 155)) == [85, 155]


def test_scan_execution_match_rejects_changed_local_dependency(tmp_path):
    dependency = tmp_path / "scan_dependency.py"
    dependency.write_text("VALUE = 1\n")
    script = tmp_path / "matched_filter_scan.py"
    script.write_text("import scan_dependency\n")
    metrics = tmp_path / "metrics.json"
    metrics.write_bytes(b"metrics")
    sidecar = tmp_path / "scan-execution.json"
    execution.write_scan_sidecar(script, "f" * 64, [], metrics, sidecar)
    assert execution.scan_execution_matches(sidecar, script, "f" * 64, [], metrics)
    dependency.write_text("VALUE = 2\n")
    assert not execution.scan_execution_matches(sidecar, script, "f" * 64, [], metrics)


def test_acquisition_match_accepts_equivalent_scalar_and_rectangular_shape(tmp_path):
    fits = tmp_path / "cutout.fits"
    fits.write_bytes(b"fits")
    inputs = {"ra_deg": 1.0, "dec_deg": 2.0, "size_px": 85, "epoch_label": "s59", "window_index": 0}
    sidecar = tmp_path / "acquisition.json"
    execution.write_acquisition_sidecar(inputs, 59, fits, sidecar)
    assert execution.acquisition_matches(sidecar, dict(inputs, size_px=[85, 85]), 59, fits)


def test_execute_plan_external_plan_does_not_move_scanner_directory(tmp_path, monkeypatch):
    import json

    plan = tmp_path / "external" / "plan.json"
    plan.parent.mkdir()
    plan.write_text(json.dumps({
        "epochs": {"s59": {"cutout_size_px": 85, "windows": [{"window_index": 0, "center_ra_deg": 1.0, "center_dec_deg": 2.0}]}},
    }))
    output = tmp_path / "out"
    seen = []

    def fake_acquire(window, epoch_label, output_root, sector, size_px):
        return {
            "epoch_label": epoch_label,
            "window_index": window["window_index"],
            "fits_path": str(output_root / "cutout.fits"),
            "sidecar_path": str(output_root / "acquisition.json"),
            "fits_sha256": "f" * 64,
            "fits_bytes": 1,
            "inputs": {},
        }

    def fake_scan(experiment_dir, acquisition, output_root, python_executable, scan_args):
        seen.append(Path(experiment_dir).resolve())
        return {
            "epoch_label": acquisition["epoch_label"],
            "window_index": acquisition["window_index"],
            "scan_metrics_path": str(output_root / "scan" / "matched-filter-scan-metrics.json"),
            "scan_metrics_sha256": "0" * 64,
            "fits_sha256": acquisition["fits_sha256"],
            "epsf_solver": "test",
            "consistency_filtered_count": 0,
        }

    monkeypatch.setattr(execution, "acquire_window", fake_acquire)
    monkeypatch.setattr(execution, "run_scan", fake_scan)
    execution.execute_plan(plan, output, {"s59": 59}, acquire_workers=1, scan_workers=1)
    assert seen == [Path(execution.__file__).resolve().parent]
    assert seen[0] != plan.parent.resolve()


def test_binned_mosaic_stitch_and_fits_roundtrip(tmp_path):
    import moving_followup_mosaic as mosaic
    from astropy.io import fits
    from astropy.wcs import WCS
    import numpy as np

    def simple_wcs():
        wcs = WCS(naxis=2)
        wcs.wcs.crpix = [42.0, 42.0]
        wcs.wcs.crval = [80.0, 20.0]
        wcs.wcs.pc = [[0.006, 0.0], [0.0, 0.006]]
        wcs.wcs.cdelt = [1.0, 1.0]
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        return wcs

    time = np.array([1.0, 2.0])
    left_flux = np.arange(2 * 3 * 4, dtype="f4").reshape(2, 3, 4)
    right_flux = np.zeros((2, 3, 4), dtype="f4")
    right_flux[:, :, :2] = left_flux[:, :, 2:]
    tiles = [
        {"path": "left", "sha256": "a", "x0": 10, "y0": 20, "flux": left_flux, "time": time, "wcs": simple_wcs(), "sector": 59, "meta": {}},
        {"path": "right", "sha256": "b", "x0": 12, "y0": 20, "flux": right_flux, "time": time, "wcs": simple_wcs(), "sector": 59, "meta": {}},
    ]
    result = mosaic.stitch_binned_tiles(tiles)
    assert result["shape"] == [3, 6]
    assert result["flux"].shape == (2, 3, 6)
    np.testing.assert_array_equal(result["flux"][:, :, :4], left_flux)
    result["tile_count"] = 2
    out = tmp_path / "mosaic.fits"
    mosaic.write_binned_mosaic_fits(result, out)
    with fits.open(out) as hdul:
        assert hdul[0].header["PREBIN"] is True
        assert hdul[1].data["FLUX"].shape == (2, 3, 6)
        np.testing.assert_array_equal(hdul[1].data["FLUX"], result["flux"])
        read_wcs = WCS(hdul[2].header).celestial
        assert read_wcs.wcs.crpix[0] == pytest.approx(result["wcs"].wcs.crpix[0])


def test_binned_mosaic_rejects_different_overlap():
    import moving_followup_mosaic as mosaic
    import numpy as np
    from astropy.wcs import WCS

    wcs = WCS(naxis=2)
    time = np.array([1.0])
    a = np.ones((1, 2, 2), dtype="f4")
    b = np.zeros((1, 2, 2), dtype="f4")
    tiles = [
        {"path": "a", "sha256": "a", "x0": 0, "y0": 0, "flux": a, "time": time, "wcs": wcs, "sector": 59, "meta": {}},
        {"path": "b", "sha256": "b", "x0": 1, "y0": 0, "flux": b, "time": time, "wcs": wcs, "sector": 59, "meta": {}},
    ]
    with pytest.raises(ValueError, match="overlapping mosaic tile pixels differ"):
        mosaic.stitch_binned_tiles(tiles)


def test_precheck_plan_window_coverage_rejects_before_acquisition(tmp_path):
    import json
    import moving_followup_execute as execution

    plan = {
        "epochs": {"s61": {"cutout_size_px": 85, "windows": [
            {"window_index": 0, "center_ra_deg": 116.0, "center_dec_deg": 3.0},
            {"window_index": 1, "center_ra_deg": 119.0, "center_dec_deg": 6.7},
        ]}}
    }
    queries = []

    def fake_query(ra, dec):
        queries.append((ra, dec))
        return [7, 88] if ra < 118 else [61]

    availability = None
    try:
        execution.precheck_plan_window_coverage(plan, {"s61": 61}, tmp_path / "out", coverage_query=fake_query)
    except execution.PlannedWindowCoverageError as exc:
        availability = exc.missing_windows
    assert availability == [{
        "epoch_label": "s61",
        "window_index": 0,
        "sector": 61,
        "center_ra_deg": 116.0,
        "center_dec_deg": 3.0,
        "available_sectors": [7, 88],
    }]
    assert queries == [(116.0, 3.0), (119.0, 6.7)]
    assert not (tmp_path / "out").exists()
