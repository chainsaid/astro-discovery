import hashlib
import json
import sys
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
