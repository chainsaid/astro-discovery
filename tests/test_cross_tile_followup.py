"""Exercise the real matched-filter search on overlapping detector cutouts."""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from astropy.wcs import WCS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/tess-tno2-sector19"))

import cross_tile_followup as union
from matched_filter_scan import scan_exact_matched_velocities


def tile(scene, x0, stop, name, rows=None):
    if rows is None:
        rows = np.arange(len(scene))
    wcs = WCS(naxis=2)
    wcs.wcs.crval = [359.98, 20]
    wcs.wcs.cdelt = [-0.006, 0.006]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crpix = [12 - x0, 10]
    return union.DetectorTile(
        key=name, detector=(59, 1, 4), origin_xy=(x0, 0), wcs=wcs,
        cadence_groups=tuple((3 * int(i), 3 * int(i) + 1, 3 * int(i) + 2) for i in rows),
        times=np.asarray(rows, dtype=float), residuals=scene[rows, :, x0:stop],
    )


def search(built, tau):
    num, ivar, weights, _ = union.prepare_union_likelihood(built.residuals, built.times, 0.8)
    velocities = np.array([0.0, 2.0, -2.0])
    offsets = np.zeros((len(tau), len(velocities)))
    return scan_exact_matched_velocities(
        num, ivar, weights, tau, velocities, np.zeros_like(velocities), offsets, offsets, 1,
    )


def test_full_scan_recovers_seam_seed_and_is_unchanged_by_duplication():
    tau = np.arange(17) - 8.0
    x, y = np.meshgrid(np.arange(51), np.arange(23))
    signal = 4.0 * np.exp(-((x - 25 - 2 * tau[:, None, None])**2 + (y - 11)**2) / 1.28)
    scene = np.random.default_rng(824).normal(0, 0.35, signal.shape) + signal
    intact = union.assemble_union([tile(scene, 0, 51, "intact")])
    a, b = tile(scene, 0, 28, "left"), tile(scene, 22, 51, "right")
    # Reference x=25 is in neither tile's legacy 8-pixel seed interior.
    assert not (8 <= 25 < 28 - 8)
    assert not (22 + 8 <= 25 < 51 - 8)
    for only in (a, b):
        assert not np.isfinite(search(union.assemble_union([only]), tau)[1, 0])
    tiled = union.assemble_union([a, b])
    duplicated = union.assemble_union([b, b, a])
    assert np.array_equal(tiled.residuals, intact.residuals, equal_nan=True)
    assert np.array_equal(tiled.residuals, duplicated.residuals, equal_nan=True)
    assert len(tiled.times) == len(tau)
    scores = search(tiled, tau)
    np.testing.assert_allclose(scores, search(intact, tau), equal_nan=True)
    assert np.nanargmax(scores[:, 0]) == 1
    assert scores[1, 1:3].tolist() == [26, 12]  # one pixel of external scan padding
    assert scores[1, 5] == pytest.approx(1.0)
    assert scores[1, 0] > 8


def test_distinct_bins_are_unioned_but_shared_original_cadences_cannot_be_rebinned():
    scene = np.ones((3, 5, 10))
    left = tile(scene, 0, 6, "left", [0, 1])
    right = tile(scene, 4, 10, "right", [1, 2])
    built = union.assemble_union([left, right])
    assert built.times.tolist() == [0, 1, 2]
    assert np.isnan(built.residuals[0, 3, 9])  # only the left cutout retained bin 0
    assert np.isfinite(built.residuals[1, 3, 9])
    with pytest.raises(ValueError, match="partially overlapping cadence"):
        union.assemble_union([left, replace(right, cadence_groups=((4, 5, 6), (7, 8, 9)))])


def test_alignment_and_detector_identity_fail_closed():
    scene = np.ones((2, 6, 10))
    a, b = tile(scene, 0, 6, "left"), tile(scene, 4, 10, "right")
    with pytest.raises(ValueError, match="single TESS detector"):
        union.assemble_union([a, replace(b, detector=(59, 2, 4))])
    with pytest.raises(ValueError, match="detector translation"):
        union.assemble_union([a, replace(b, origin_xy=(5, 0))])
    with pytest.raises(ValueError, match="different corrected times"):
        union.assemble_union([a, replace(b, times=b.times + 0.01)])
    with pytest.raises(ValueError, match="voxel limit"):
        union.assemble_union([a, b], max_voxels=20)


def test_overlap_is_chosen_by_interior_not_measured_brightness():
    scene = np.zeros((2, 7, 13))
    a, b = tile(scene, 0, 8, "left"), tile(scene + 99, 4, 13, "right")
    merged = union.assemble_union([b, a]).residuals
    assert merged[0, 4, 5] == 0  # detector x=4: safely inside a, first column of b
    assert merged[0, 4, 8] == 99  # detector x=7: last column of a, inside b


def test_real_fits_columns_bind_group_membership_to_retained_binned_times(tmp_path):
    from astropy.io import fits

    header = fits.Header({"SECTOR": 59, "CAMERA": 1, "CCD": 4, "TIMESYS": "TDB",
                          "BJDREFI": 2457000, "BJDREFF": 0.0})
    data = fits.BinTableHDU.from_columns([
        fits.Column(name="TIME", format="D", array=[10, 10, 10, 11, 11, 11]),
        fits.Column(name="TIMECORR", format="D", array=[0, 0, 0, 0.01, 0.01, 0.01]),
        fits.Column(name="QUALITY", format="J", array=[0, 0, 0, 0, 0, 0]),
        fits.Column(name="CADENCENO", format="J", array=np.zeros(6, dtype=int)),
        fits.Column(name="FFI_FILE", format="42A", array=[
            f"tess202200100{i:02d}00-s0059-1-4-0001-s_ffi.fits" for i in range(6)
        ]),
    ])
    for axis, origin in [(1, 7), (2, 19)]:
        data.header[f"{axis}CRV5P"] = origin
        data.header[f"{axis}CRP5P"] = 1
        data.header[f"{axis}CDL5P"] = 1.0
    filename = tmp_path / "tile.fits"
    fits.HDUList([fits.PrimaryHDU(header=header), data]).writeto(filename)
    tm = np.array([10.99, 10.99, 10.99]).mean()
    assert union.read_tile_lineage(filename, 3, [False, True], np.array([tm])) == (
        (59, 1, 4), (7, 19), ((2022001000300, 2022001000400, 2022001000500),),
    )
    with pytest.raises(ValueError, match="does not match reconstructed scan times"):
        union.read_tile_lineage(filename, 3, [False, True], np.array([10]))


def test_experiment_entry_point_can_scan_union_without_injection_truth():
    from moving_followup_injection_validation import prepare_followup_union_state, scan_followup_union

    class OrbitalObserver:
        @staticmethod
        def position_equatorial(jd):
            a = (np.asarray(jd) - 2457010.0) * 0.017 + 1.2
            return np.stack([np.cos(a), np.sin(a), np.zeros_like(a)], axis=-1)

    scene = np.random.default_rng(291).normal(0, 1, (17, 21, 29))
    settings = {
        "bin_hours": 3, "filter_sigma": 0.8, "velocity_step": 0.5, "min_speed": 1.0,
        "max_speed": 2.5, "parallactic_cone_deg": 25, "ephemeris_step_hours": 3,
        "oriented_velocity_grid": True, "calibrate_candidates": 10,
    }
    states = [
        {"label": cut.key, "epoch_label": "s59", "reference_epoch_btjd": 8,
         "settings": settings, "detector": cut.detector, "origin_xy": cut.origin_xy,
         "wcs": cut.wcs, "cadence_groups": cut.cadence_groups, "tm": cut.times,
         "raw_flux": cut.residuals, "static_models": np.zeros_like(cut.residuals)}
        for cut in (tile(scene, 0, 20, "left"), tile(scene, 9, 29, "right"))
    ]
    prepared = prepare_followup_union_state(states, OrbitalObserver())
    rows, result = scan_followup_union(states, prepared, use_gpu=False)
    assert result["trial_count"] > 0
    assert len(prepared["tm"]) == 17
    assert rows and np.isfinite(rows[0]["raw_matched_filter_snr"])
    assert rows[0]["paper_consistency_passed"] is False
