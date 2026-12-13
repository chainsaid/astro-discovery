import sys
import unittest
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19"
sys.path.insert(0, str(EXPERIMENT))

try:
    import numpy as np
    from astropy.coordinates import SkyCoord
    from astropy.table import Table
    from astropy.wcs import WCS

    from gaia_starfield import (
        gaia_cache_matches,
        prepare_gaia_table,
        query_radius_deg,
        subtract_gaia_model,
        tess_magnitude,
    )
except ImportError as exc:  # experiment dependencies are optional for the stdlib framework tests
    np = None
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


@unittest.skipIf(np is None, f"experiment dependencies unavailable: {IMPORT_ERROR}")
class GaiaStarfield(unittest.TestCase):
    def test_tess_magnitude_uses_color_or_fallback(self):
        converted = tess_magnitude(
            np.array([12.0, 14.0]),
            np.array([12.4, np.nan]),
            np.array([11.9, np.nan]),
        )
        self.assertTrue(np.isfinite(converted).all())
        self.assertAlmostEqual(converted[1], 14.0 - 0.430)

    def test_gaia_cache_metadata_must_match_query_cone(self):
        import tempfile

        center = SkyCoord(79.0, 39.0, unit="deg", frame="icrs")
        table = Table({"ra": [79.0]})
        table.meta["query_center_ra_deg"] = float(center.ra.deg)
        table.meta["query_center_dec_deg"] = float(center.dec.deg)
        table.meta["query_radius_deg"] = query_radius_deg(85)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache.ecsv"
            table.write(path, format="ascii.ecsv")
            cached = Table.read(path, format="ascii.ecsv")
        self.assertTrue(gaia_cache_matches(cached, center, 85))
        self.assertFalse(gaia_cache_matches(cached, center, 84))
        self.assertFalse(gaia_cache_matches(cached, SkyCoord(79.1, 39.0, unit="deg", frame="icrs"), 85))
        cached.meta.pop("query_radius_deg")
        self.assertFalse(gaia_cache_matches(cached, center, 85))

    def test_prepare_gaia_table_projects_and_filters_sources(self):
        wcs = WCS(naxis=2)
        wcs.wcs.crpix = [0.0, 0.0]
        wcs.wcs.crval = [79.0, 39.0]
        scale = 21.0 / 3600.0
        wcs.wcs.cd = np.array([[scale, 0.0], [0.0, scale]])
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        catalog = Table({
            "DESIGNATION": ["inside", "outside"],
            "phot_g_mean_mag": [12.0, 13.0],
            "phot_bp_mean_mag": [12.2, 13.2],
            "phot_rp_mean_mag": [11.8, 12.8],
            "ra": [79.0, 80.0],
            "dec": [39.0, 39.0],
            "pmra": [0.0, 0.0],
            "pmdec": [0.0, 0.0],
            "ref_epoch": [2016.0, 2016.0],
        })
        table = prepare_gaia_table(catalog, wcs, np.array([2000.0]), 19, (30, 30))
        self.assertEqual(len(table), 1)
        self.assertIn("tess_flux_ratio", table.colnames)
        self.assertIn("sector_19_x", table.colnames)
        self.assertAlmostEqual(float(table["tess_flux_ratio"][0]), 1.0)
        self.assertGreater(query_radius_deg(85), 0.3)

    def test_quality_bins_retain_partially_covered_frames(self):
        from gaia_pilot import quality_bins

        residuals = np.ones((4, 4, 4), dtype=float)
        residuals[0, :, -2:] = np.nan
        residuals[1] = np.nan
        coefficients = np.ones((4, 3), dtype=float)
        use, meta = quality_bins(residuals, coefficients, background_sigma=0.0)
        self.assertEqual(use.tolist(), [True, False, True, True])
        self.assertEqual(meta["finite_residual_bins"], 3)
        self.assertEqual(meta["min_finite_fraction"], 0.5)

    def test_quality_bins_reject_nonfinite_coefficients(self):
        from gaia_pilot import quality_bins

        residuals = np.ones((2, 3, 3), dtype=float)
        coefficients = np.ones((2, 2), dtype=float)
        coefficients[1, 0] = np.nan
        use, meta = quality_bins(residuals, coefficients, background_sigma=0.0)
        self.assertEqual(use.tolist(), [True, False])
        self.assertEqual(meta["coefficient_nonfinite_rejected_bin_indices"], [1])

    def test_clean_preserves_partial_coverage_mask(self):
        import pilot

        rng = np.random.default_rng(4)
        flux = rng.normal(size=(7, 8, 8))
        flux[:, :, -2:] = np.nan
        cleaned, scale, weights = pilot.clean(flux, np.arange(7.0))
        self.assertTrue(np.isnan(cleaned[:, :, -2:]).all())
        self.assertTrue(np.isfinite(cleaned[:, :, :-2]).all())
        self.assertTrue(np.isfinite(scale[:, :-2]).all())
        self.assertTrue(np.isfinite(weights).all())

    def test_fast_epsf_solver_matches_strict_solver_on_static_star(self):
        from types import SimpleNamespace

        from gaia_starfield import EPSF_SOLVER_FAST_NORMAL_EQUATIONS, EPSF_SOLVER_RANK_REVEALING

        size = 21
        y, x = np.indices((size, size))
        cx, cy = 10.2, 9.8
        psf = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * .8 ** 2))
        psf /= psf.sum()
        flux = np.array([5 + .02 * x + .01 * y + (100 + 2 * t) * psf for t in range(4)]).astype("f4")
        gaia = Table({
            "DESIGNATION": ["synthetic"],
            "tess_mag": [10.0],
            "tess_flux": [1.0],
            "tess_flux_ratio": [1.0],
            "sector_1_x": [cx],
            "sector_1_y": [cy],
        })
        source = SimpleNamespace(
            size=size,
            sector=1,
            time=np.arange(4.0),
            flux=flux,
            quality=np.zeros(4, dtype=np.int32),
            mask=np.ma.masked_array(np.ones((size, size)), mask=np.zeros((size, size), dtype=bool)),
            gaia=gaia,
        )
        strict_residuals, _, strict_coefficients, _ = subtract_gaia_model(
            source, epsf_solver=EPSF_SOLVER_RANK_REVEALING,
        )
        fast_residuals, _, fast_coefficients, diagnostics = subtract_gaia_model(
            source, epsf_solver=EPSF_SOLVER_FAST_NORMAL_EQUATIONS,
        )
        np.testing.assert_allclose(fast_coefficients, strict_coefficients, rtol=1e-6, atol=3e-6)
        np.testing.assert_allclose(fast_residuals, strict_residuals, rtol=1e-5, atol=1e-6)
        self.assertEqual(diagnostics["epsf_solver"], EPSF_SOLVER_FAST_NORMAL_EQUATIONS)

    def test_static_star_is_forward_modeled_and_subtracted(self):
        from types import SimpleNamespace

        size = 21
        y, x = np.indices((size, size))
        cx, cy = 10.2, 9.8
        psf = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * .8 ** 2))
        psf /= psf.sum()
        flux = np.array([5 + .02 * x + .01 * y + (100 + 2 * t) * psf for t in range(4)]).astype("f4")
        gaia = Table({
            "DESIGNATION": ["synthetic"],
            "tess_mag": [10.0],
            "tess_flux": [1.0],
            "tess_flux_ratio": [1.0],
            "sector_1_x": [cx],
            "sector_1_y": [cy],
        })
        source = SimpleNamespace(
            size=size,
            sector=1,
            time=np.arange(4.0),
            flux=flux,
            quality=np.zeros(4, dtype=np.int32),
            mask=np.ma.masked_array(np.ones((size, size)), mask=np.zeros((size, size), dtype=bool)),
            gaia=gaia,
        )
        residuals, models, coefficients, diagnostics = subtract_gaia_model(source)
        self.assertEqual(diagnostics["epsf_failures"], [])
        self.assertTrue(np.isfinite(coefficients).all())
        self.assertLess(float(np.nanmax(np.abs(residuals))), 1e-5)
        static_peak = float(np.max(flux[0] - (5 + .02 * x + .01 * y)))
        removed = float(np.max(models[0]) / static_peak)
        self.assertGreater(removed, .9)


if __name__ == "__main__":
    unittest.main()


def test_rectangular_psf_matrix_matches_square_tglc_and_spans_rectangle():
    import tglc.effective_psf as tglc_psf
    import gaia_starfield
    from astropy.table import Table

    def source(shape):
        ny, nx = shape
        gaia = Table({
            "tess_flux_ratio": [1.0],
            "sector_19_x": [nx / 2],
            "sector_19_y": [ny / 2],
        })
        return gaia_starfield.CutoutSource(
            size=nx if nx == ny else (ny, nx), sector=19, time=np.array([0.0]),
            flux=np.zeros((1, ny, nx), dtype="f4"), quality=np.zeros(1, dtype=np.int32),
            mask=np.ma.ones((ny, nx)), gaia=gaia,
        )

    square = source((8, 8))
    ours, *_ = gaia_starfield.get_psf_matrix(square, psf_size=5, factor=2)
    theirs, *_ = tglc_psf.get_psf(square, psf_size=5, factor=2)
    assert np.allclose(ours, theirs, rtol=0.0, atol=1e-14)
    rect, *_ = gaia_starfield.get_psf_matrix(source((5, 9)), psf_size=5, factor=2)
    assert rect.shape[0] == 5 * 9 + (5 * 2 + 1) ** 2
    assert rect.shape[1] == (5 * 2 + 1) ** 2 + 3


def test_subtract_gaia_model_accepts_rectangular_shape():
    import gaia_starfield
    from astropy.table import Table

    ny, nx = 15, 17
    gaia = Table({
        "tess_flux_ratio": [1.0],
        "sector_19_x": [8.0],
        "sector_19_y": [7.0],
    })
    source = gaia_starfield.CutoutSource(
        size=(ny, nx), sector=19, time=np.array([0.0, 1.0]),
        flux=(100.0 + np.random.default_rng(4).normal(size=(2, ny, nx))).astype("f4"), quality=np.zeros(2, dtype=np.int32),
        mask=np.ma.ones((ny, nx)), gaia=gaia,
    )
    residuals, models, coefficients, diagnostics = gaia_starfield.subtract_gaia_model(
        source, psf_size=5, factor=2, epsf_solver=gaia_starfield.EPSF_SOLVER_FAST_NORMAL_EQUATIONS,
    )
    assert residuals.shape == (2, ny, nx)
    assert models.shape == (2, ny, nx)
    assert coefficients.shape[0] == 2
    assert np.isfinite(coefficients).all()
    assert diagnostics["epsf_failures"] == []
