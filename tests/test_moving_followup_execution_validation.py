import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "experiments" / "tess-tno2-sector19"))
from moving_followup_execution_validation import (  # noqa: E402
    load_ephemeris_from_scan_caches,
    public_candidate,
)


def test_public_candidate_strips_internal_objects():
    row = {
        "rank": 1,
        "x": 2,
        "y": 3,
        "vx": -1.0,
        "vy": 0.2,
        "raw_matched_filter_snr": 8.0,
        "ra_deg": 10.0,
        "dec_deg": 20.0,
        "epoch_label": "s59",
        "window_index": 0,
        "duplicate_member_count": 2,
        "scan_metrics_object": {"large": True},
        "wcs_object": object(),
    }
    public = public_candidate(row)
    assert public["rank"] == 1
    assert public["duplicate_member_count"] == 2
    assert "scan_metrics_object" not in public
    assert "wcs_object" not in public


def test_execution_validation_artifact_recovers_tno2_chain():
    import json

    artifact = json.loads((Path(__file__).parent.parent / "experiments" / "tess-tno2-sector19" / "moving-followup-execution-validation.json").read_text())
    assert artifact["schema"] == "astro-moving-followup-execution-validation-v1"
    assert artifact["execution"]["scan_count"] == 11
    experiment = Path(__file__).parent.parent / "experiments" / "tess-tno2-sector19"
    discovery_scan = json.loads((experiment / "matched-filter-scan-metrics-s19.json").read_text())
    assert artifact["inputs"]["discovery_fits_sha256"] == discovery_scan["fits_sha256"]
    assert artifact["execution"]["epsf_solver_counts"] == {"rank-revealing-gelsy": 11}
    assert "--no-time-controls" in artifact["execution"]["scan_args"]
    assert artifact["execution"]["window_counts"] == {"s59": 3, "s73": 8}
    assert artifact["execution"]["deduplicated_candidate_counts"] == {"s59": 30, "s73": 74}
    matches = artifact["selected_chain"]["epoch_matches"]
    assert matches["s59"]["candidate"]["rank"] == 5
    assert matches["s59"]["candidate"]["paper_consistency_passed"] is True
    assert matches["s73"]["candidate"]["rank"] == 2
    assert matches["s73"]["candidate"]["paper_consistency_passed"] is False
    assert 1.5 < artifact["selected_chain"]["nearest_alternative_chain_score_ratio"] < 1.6
    assert artifact["selected_chain"]["nearest_alternative_chain"]["replaced_epoch"] == "s73"
    scorecard = artifact["post_selection_chain_scorecard"]
    assert scorecard["s59"]["position_error_px"] < 0.05
    assert scorecard["s73"]["position_error_px"] < 0.05
    assert scorecard["s59"]["velocity_error_px_day"] == 0.0
    assert scorecard["s73"]["velocity_error_px_day"] == 0.0


def test_ephemeris_loader_uses_each_scan_cache_without_duplicate_windows(tmp_path, monkeypatch):
    import moving_followup_execution_validation as validation

    calls = []

    def fake_load_windows(windows, cache_dir, step_hours, cache_only):
        calls.append((list(windows), str(cache_dir), step_hours, cache_only))
        class Loaded:
            segments = [("segment", str(cache_dir))]
        return Loaded()

    monkeypatch.setattr(validation.TessEphemeris, "load_windows", fake_load_windows)
    scan = {"reference_epoch_btjd": 2000.0, "time_offset_range_days": [-1.0, 1.0]}
    first_cache = tmp_path / "s59-window0" / "tess-ephemeris-cache"
    second_cache = tmp_path / "s73-window0" / "tess-ephemeris-cache"
    ephemeris = load_ephemeris_from_scan_caches([
        (scan, first_cache),
        (scan, first_cache),
        (scan, second_cache),
    ])
    assert len(calls) == 2
    assert calls[0][2:] == (3.0, True)
    assert len(ephemeris.segments) == 2


def test_ephemeris_loader_retains_distinct_window_spans(tmp_path, monkeypatch):
    import moving_followup_execution_validation as validation

    calls = []

    def fake_load_windows(windows, cache_dir, step_hours, cache_only):
        calls.append(list(windows))
        class Loaded:
            segments = [("segment", windows[0])]
        return Loaded()

    monkeypatch.setattr(validation.TessEphemeris, "load_windows", fake_load_windows)
    narrow = {"reference_epoch_btjd": 2000.0, "time_offset_range_days": [-1.0, 1.0]}
    wide = {"reference_epoch_btjd": 2000.0, "time_offset_range_days": [-2.0, 2.0]}
    ephemeris = load_ephemeris_from_scan_caches([
        (narrow, tmp_path / "window0" / "tess-ephemeris-cache"),
        (wide, tmp_path / "window1" / "tess-ephemeris-cache"),
    ])
    assert len(calls) == 2
    assert len(ephemeris.segments) == 2
