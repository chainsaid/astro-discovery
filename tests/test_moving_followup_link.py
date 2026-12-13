import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "experiments" / "tess-tno2-sector19"))
import moving_followup_link as link  # noqa: E402


def test_state_extrapolation_is_linear():
    state = {
        "reference_epoch_btjd": 10.0,
        "heliocentric_reference_xi_deg": 1.0,
        "heliocentric_reference_eta_deg": -2.0,
        "heliocentric_rate_xi_deg_day": 0.1,
        "heliocentric_rate_eta_deg_day": -0.2,
    }
    out = link.extrapolate_state(state, 20.0)
    assert out["xi_deg"] == 2.0
    assert out["eta_deg"] == -4.0


def test_identical_states_have_zero_residual():
    state = {
        "reference_epoch_btjd": 10.0,
        "heliocentric_reference_xi_deg": 1.0,
        "heliocentric_reference_eta_deg": -2.0,
        "heliocentric_rate_xi_deg_day": 0.1,
        "heliocentric_rate_eta_deg_day": -0.2,
    }
    later = dict(state, reference_epoch_btjd=20.0, heliocentric_reference_xi_deg=2.0, heliocentric_reference_eta_deg=-4.0)
    residual = link.state_residual(state, later)
    assert residual["position_norm_deg"] < 1e-12
    assert residual["rate_norm_deg_day"] < 1e-12


def test_scan_fits_lineage_rejects_mismatch(tmp_path):
    path = tmp_path / "cutout.fits"
    path.write_bytes(b"fits")
    try:
        link.validate_scan_fits_lineage({"fits_sha256": "0" * 64}, path)
    except ValueError as exc:
        assert "FITS hash" in str(exc)
    else:
        raise AssertionError("mismatched scan input was accepted")


def test_tno2_followup_link_validation_artifact():
    import json

    artifact = json.loads((Path(__file__).parent.parent / "experiments" / "tess-tno2-sector19" / "moving-followup-link-tno2-validation.json").read_text())
    assert artifact["selected_candidate"]["rank"] == 5
    assert artifact["selected_candidate"]["x"] == 52
    assert artifact["selected_candidate"]["y"] == 17
    assert artifact["selection_margin"]["second_to_best_score_ratio"] > 100.0
    assert artifact["post_selection_chain_scorecard"]["position_error_px"] < 2.0
    assert artifact["post_selection_chain_scorecard"]["velocity_within_one_grid_step"]


def test_scan_ephemeris_window_matches_scan_cache_bounds():
    from moving_followup_link_validation import scan_ephemeris_window

    window = scan_ephemeris_window({"reference_epoch_btjd": 100.0, "time_offset_range_days": [-2.0, 3.0]})
    assert window == (2457096.0, 2457104.0)


def test_acquisition_lineage_rejects_moved_window(tmp_path):
    import json
    from moving_followup_link_validation import validate_acquisition_lineage

    root = Path(__file__).parent.parent / "experiments" / "tess-tno2-sector19"
    acquisition = json.loads((root / "moving-followup-acquisition-s59-window0.json").read_text())
    plan = json.loads((root / "moving-followup-plan-tno2-validation.json").read_text())
    scan = json.loads((root / "moving-followup-scan-s59-window0-metrics.json").read_text())
    fits_path = tmp_path / "cutout.fits"
    fits_path.write_bytes(b"test fits")
    import hashlib
    acquisition["fits_sha256"] = hashlib.sha256(b"test fits").hexdigest()
    moved = json.loads(json.dumps(plan))
    moved["epochs"]["s59"]["windows"][0]["center_ra_deg"] += 0.001
    undersized = json.loads(json.dumps(acquisition))
    undersized["inputs"]["size_px"] = 84
    scan84 = json.loads(json.dumps(scan))
    scan84["cutout_shape"] = [84, 84]
    try:
        validate_acquisition_lineage(undersized, plan, scan84, fits_path, "s59", 0)
    except ValueError as exc:
        assert "planned window" in str(exc)
    else:
        raise AssertionError("undersized acquisition evidence was accepted")
    try:
        validate_acquisition_lineage(acquisition, moved, scan, fits_path, "s59", 0)
    except ValueError as exc:
        assert "planned window" in str(exc)
    else:
        raise AssertionError("stale acquisition evidence was accepted for a moved window")


def test_deduplicate_window_candidates_merges_close_positions():
    first = {
        "rank": 1, "ra_deg": 10.0, "dec_deg": 20.0, "raw_matched_filter_snr": 9.0,
        "tangent_rate_deg_day": [0.001, 0.0], "epoch_label": "s59", "window_index": 0,
    }
    duplicate = dict(first, rank=2, ra_deg=10.0001, raw_matched_filter_snr=8.0, window_index=1)
    distinct = dict(first, rank=3, ra_deg=10.1, raw_matched_filter_snr=7.0, window_index=1)
    rows = link.deduplicate_window_candidates([first, duplicate, distinct])
    assert len(rows) == 2
    merged = next(row for row in rows if row["rank"] == 1)
    assert merged["duplicate_member_count"] == 2
    assert len(merged["duplicate_sources"]) == 2


def test_deduplicate_window_candidates_rejects_same_position_different_rate():
    first = {
        "rank": 1, "ra_deg": 10.0, "dec_deg": 20.0, "raw_matched_filter_snr": 9.0,
        "tangent_rate_deg_day": [0.001, 0.0], "epoch_label": "s59", "window_index": 0,
    }
    other = dict(first, rank=2, tangent_rate_deg_day=[0.002, 0.0], window_index=1)
    assert len(link.deduplicate_window_candidates([first, other])) == 2
