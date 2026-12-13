"""Gaia forward-model subtraction for the TESS Sector 19 cutout.

The numerical ePSF fit is TGLC's linear model. This module supplies the local
cutout wrapper needed by the moving-object experiment: Gaia metadata retrieval,
three-hour binning, and model subtraction.
"""
import hashlib
from dataclasses import dataclass
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from astroquery.gaia import Gaia
from tglc.astrometry import (
    MODEL_CATALOG_HALO,
    in_model_catalog,
    persistent_bad_pixels,
    propagate_catalog_positions,
)
from scipy.linalg import cho_factor, cho_solve
from tglc.effective_psf import _source_pixel_mask, fit_psf, get_psf
from tglc import __version__ as TGLC_VERSION

STAR_MODEL_CACHE_VERSION = "gaia-epsf-v1"
EPSF_SOLVER_RANK_REVEALING = "rank-revealing-gelsy"
EPSF_SOLVER_FAST_NORMAL_EQUATIONS = "fast-normal-equations-v1"
EPSF_SOLVERS = {EPSF_SOLVER_RANK_REVEALING, EPSF_SOLVER_FAST_NORMAL_EQUATIONS}

GAIA_COLUMNS = [
    "DESIGNATION",
    "phot_g_mean_mag",
    "phot_bp_mean_mag",
    "phot_rp_mean_mag",
    "ra",
    "dec",
    "pmra",
    "pmdec",
    "ref_epoch",
]


@dataclass
class CutoutSource:
    size: int
    sector: int
    time: np.ndarray
    flux: np.ndarray
    quality: np.ndarray
    mask: np.ma.MaskedArray
    gaia: Table


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tess_bin_groups(time, bin_hours, min_frames_per_bin=3):
    """Original row indices for the time bins used by the cutout scanner."""
    if not len(time) or not np.isfinite(time).all():
        raise ValueError("no usable finite exposure times")
    if not np.isfinite(bin_hours) or bin_hours <= 0:
        raise ValueError("bin hours must be positive")
    index = np.floor((time - time.min()) * 24.0 / bin_hours).astype(int)
    order = np.argsort(index, kind="stable")
    starts = np.flatnonzero(np.diff(index[order])) + 1
    return [group for group in np.split(order, starts) if len(group) >= min_frames_per_bin]


def load_tess_cutout(path, bin_hours=3.0, min_frames_per_bin=3):
    """Read a TESScut FITS file and average quality-selected rows in time bins."""
    with fits.open(path) as hdul:
        data = hdul[1].data
        wcs = WCS(hdul[2].header).celestial
        sector = int(hdul[0].header.get("SECTOR", hdul[1].header.get("SECTOR", 0)))
        use = (data["QUALITY"] == 0) & np.isfinite(data["TIME"])
        flux = data["FLUX"][use].astype("f4")
        if "TIMECORR" in data.columns.names:
            time = np.asarray(data["TIME"][use] - data["TIMECORR"][use], float)
        else:
            time = np.asarray(data["TIME"][use], float)
    groups = tess_bin_groups(time, bin_hours, min_frames_per_bin)
    binned_time = np.array([time[group].mean() for group in groups])
    binned_flux = np.array([flux[group].mean(axis=0) for group in groups], dtype="f4")
    meta = {
        "rows_read": int(use.size),
        "rows_quality_selected": int(use.sum()),
        "bins": int(len(groups)),
        "bin_hours": float(bin_hours),
        "min_frames_per_bin": int(min_frames_per_bin),
        "sector": sector,
        "cutout_shape": [int(x) for x in flux.shape[-2:]],
    }
    return binned_flux, binned_time, wcs, meta


def query_radius_deg(size, pixel_arcsec=21.0, halo=MODEL_CATALOG_HALO):
    return float((size + 2 * halo) * pixel_arcsec / np.sqrt(2) / 3600.0)


def gaia_cache_matches(table, center, size):
    """Return whether cached ECSV metadata describes this exact cone query."""
    radius = query_radius_deg(size)
    try:
        return (
            np.isclose(float(table.meta["query_center_ra_deg"]), float(center.ra.deg), rtol=0, atol=1e-10)
            and np.isclose(float(table.meta["query_center_dec_deg"]), float(center.dec.deg), rtol=0, atol=1e-10)
            and np.isclose(float(table.meta["query_radius_deg"]), radius, rtol=1e-12, atol=0)
        )
    except (KeyError, TypeError, ValueError):
        return False


def query_gaia(center, size, cache_path=None):
    """Query Gaia DR3 or read a cached ECSV result for the same cone."""
    cache_path = None if cache_path is None else Path(cache_path)
    radius = query_radius_deg(size)
    if cache_path is not None and cache_path.exists():
        cached = Table.read(cache_path, format="ascii.ecsv")
        if gaia_cache_matches(cached, center, size):
            return cached
    Gaia.ROW_LIMIT = -1
    Gaia.MAIN_GAIA_TABLE = "gaiadr3.gaia_source"
    result = Gaia.cone_search_async(center, radius=radius * u.deg, columns=GAIA_COLUMNS).get_results()
    result.meta["query_center_ra_deg"] = float(center.ra.deg)
    result.meta["query_center_dec_deg"] = float(center.dec.deg)
    result.meta["query_radius_deg"] = float(radius)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        result.write(cache_path, format="ascii.ecsv", overwrite=True)
    return result


def tess_magnitude(g_mag, bp_mag, rp_mag):
    """Approximate TESS magnitude from Gaia DR3, using TGLC's color relation."""
    color = bp_mag - rp_mag
    converted = g_mag - 0.00522555 * color**3 + 0.0891337 * color**2 - 0.633923 * color + 0.0324473
    return np.where(np.isfinite(converted), converted, g_mag - 0.430)


def prepare_gaia_table(catalog, wcs, time, sector, shape):
    """Propagate Gaia positions and convert them to cutout pixel coordinates."""
    catalog = catalog.copy(copy_data=True)
    for column in ("phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag", "pmra", "pmdec"):
        catalog[column] = np.ma.asarray(catalog[column], dtype=float).filled(np.nan)
    catalog = propagate_catalog_positions(catalog, time)
    xy = wcs.all_world2pix(np.column_stack((catalog["ra_epoch"], catalog["dec_epoch"])), 0)
    x, y = xy[:, 0], xy[:, 1]
    tmag = tess_magnitude(
        np.asarray(catalog["phot_g_mean_mag"], dtype=float),
        np.asarray(catalog["phot_bp_mean_mag"], dtype=float),
        np.asarray(catalog["phot_rp_mean_mag"], dtype=float),
    )
    usable = in_model_catalog(x, y, shape) & np.isfinite(tmag) & (catalog["phot_g_mean_mag"] < 25)
    table = catalog[usable]
    x, y, tmag = x[usable], y[usable], tmag[usable]
    flux = 10 ** (-tmag / 2.5)
    table["tess_mag"] = tmag
    table["tess_flux"] = flux
    table["tess_flux_ratio"] = flux / np.max(flux)
    table[f"sector_{sector}_x"] = x
    table[f"sector_{sector}_y"] = y
    table.sort("tess_mag")
    return table


def make_source(fits_path, gaia_cache=None, bin_hours=3.0):
    """Build the minimal source object consumed by TGLC's numerical ePSF fit."""
    flux, time, wcs, meta = load_tess_cutout(fits_path, bin_hours=bin_hours)
    size = int(flux.shape[-1])
    if flux.shape[-2] != size:
        raise ValueError("only square cutouts are supported")
    center_xy = np.array([[(size - 1) / 2, (size - 1) / 2]])
    center = SkyCoord(*wcs.all_pix2world(center_xy, 0)[0], unit=u.deg, frame="icrs")
    catalog = query_gaia(center, size, cache_path=gaia_cache)
    gaia = prepare_gaia_table(catalog, wcs, time, meta["sector"], flux.shape[1:])
    mask = np.ma.masked_array(np.ones(flux.shape[1:]), mask=persistent_bad_pixels(flux))
    quality = np.zeros(len(time), dtype=np.int32)
    source = CutoutSource(size=size, sector=meta["sector"], time=time, flux=flux,
                          quality=quality, mask=mask, gaia=gaia)
    meta.update(
        gaia_rows=int(len(gaia)),
        center_ra=float(center.ra.deg),
        center_dec=float(center.dec.deg),
        query_radius_deg=query_radius_deg(size),
    )
    return source, wcs, meta


def fit_psf_fast_normal_equations(A, source, over_size, power=0.8, time=0,
                                  saturation_limit=80000.0, saturation_dilation=1,
                                  extra_pixel_mask=None, refinement_steps=1):
    """Fast full-rank least-squares solve used for large mining scans.

    This solves the same weighted linear system as TGLC's rank-revealing fit,
    but uses normal equations plus iterative refinement.  It is intended for
    scan/injection-consistent mining triage, while the strict rank-revealing
    solver remains the default regression baseline.  Numerically failed systems
    fall back to the strict fit.
    """
    saturated_index = _source_pixel_mask(
        source, time, saturation_limit, saturation_dilation, extra_pixel_mask,
    ).flatten()
    flux = source.flux[time].flatten()
    usable = ~saturated_index
    failed = np.full(A.shape[1], np.nan)
    if not np.any(usable):
        return failed
    saturated_index |= flux < 0.8 * np.median(flux[usable])
    b = np.delete(flux, saturated_index)
    scaler = np.abs(b) ** power
    b = np.append(b, np.zeros(over_size ** 2))
    scaler = np.append(scaler, np.ones(over_size ** 2))
    matrix = np.delete(A, np.where(saturated_index), 0) / scaler[:, np.newaxis]
    values = b / scaler
    valid = np.isfinite(values) & np.isfinite(matrix).all(axis=1)
    if np.count_nonzero(valid) < matrix.shape[1]:
        return failed
    matrix = matrix[valid]
    values = values[valid]
    try:
        normal_matrix = matrix.T @ matrix
        normal_values = matrix.T @ values
        factorized = cho_factor(normal_matrix, check_finite=False)
        fit = cho_solve(factorized, normal_values, check_finite=False)
        for _ in range(int(refinement_steps)):
            residual = values - matrix @ fit
            correction = cho_solve(factorized, matrix.T @ residual, check_finite=False)
            fit = fit + correction
            if not np.isfinite(fit).all():
                raise np.linalg.LinAlgError("nonfinite fast least-squares fit")
            scale = max(1.0, float(np.max(np.abs(fit))))
            if float(np.max(np.abs(correction))) <= 1e-11 * scale:
                break
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        return fit_psf(
            A, source, over_size, power=power, time=time,
            saturation_limit=saturation_limit, saturation_dilation=saturation_dilation,
            extra_pixel_mask=extra_pixel_mask,
        )
    return fit


def subtract_gaia_model(source, psf_size=11, factor=2, power=1.4, progress=None,
                        epsf_solver=EPSF_SOLVER_RANK_REVEALING):
    """Fit the Gaia+ePSF linear model to each binned frame and subtract it.

    Returns residuals, models, ePSF coefficients, and diagnostics. The first
    ``size**2`` rows of TGLC's design matrix are the detector pixels; later rows
    are edge-compression regularization, not data.
    """
    if epsf_solver not in EPSF_SOLVERS:
        raise ValueError(f"unknown ePSF solver {epsf_solver!r}")
    a, _, over_size, _, _ = get_psf(source, psf_size=psf_size, factor=factor)
    pixel_rows = source.size**2
    pixel_a = a[:pixel_rows]
    shape = source.flux.shape[1:]
    residuals = np.full_like(source.flux, np.nan, dtype="f4")
    models = np.full_like(source.flux, np.nan, dtype="f4")
    coefficients = np.full((len(source.time), a.shape[1]), np.nan, dtype="f8")
    failures = []
    for j in range(len(source.time)):
        if epsf_solver == EPSF_SOLVER_FAST_NORMAL_EQUATIONS:
            fit = fit_psf_fast_normal_equations(a, source, over_size, power=power, time=j)
        else:
            fit = fit_psf(a, source, over_size, power=power, time=j)
        coefficients[j] = fit
        if not np.isfinite(fit).all():
            failures.append(j)
            continue
        model = (pixel_a @ fit).reshape(shape)
        models[j] = model
        residuals[j] = source.flux[j] - model
        if progress is not None:
            progress(j + 1, len(source.time))
    input_median = np.nanmedian(np.abs(source.flux - np.nanmedian(source.flux, axis=0)))
    residual_median = np.nanmedian(np.abs(residuals - np.nanmedian(residuals, axis=0)))
    diagnostics = {
        "epsf_failures": [int(x) for x in failures],
        "epsf_coefficients_shape": list(coefficients.shape),
        "psf_size": int(psf_size),
        "oversampling_factor": int(factor),
        "fit_power": float(power),
        "epsf_solver": str(epsf_solver),
        "median_abs_input_minus_static_median": float(input_median),
        "median_abs_residual_minus_static_median": float(residual_median),
    }
    return residuals, models, coefficients, diagnostics
