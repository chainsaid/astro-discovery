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
from tglc.effective_psf import (
    _is_full_frame_source,
    _psf_axis_samples,
    _source_pixel_mask,
    bilinear,
    fit_psf,
)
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


def source_image_shape(source):
    return tuple(int(x) for x in source.flux.shape[1:])


def get_psf_matrix(source, factor=2, psf_size=11, edge_compression=1e-4, c=np.array([0, 0, 0])):
    """Rectangular generalization of TGLC's linear ePSF design matrix.

    TGLC's public ``get_psf`` assumes square cutouts through a scalar
    ``source.size``.  The matrix construction itself is row-major pixel
    flattening, so the same bilinear star model generalizes directly to
    independent height/width dimensions.
    """
    del c  # The upstream implementation accepts but does not use this manual shift.
    if factor <= 0 or int(factor) != factor or factor % 2 != 0:
        raise ValueError("Factor must be a positive even integer.")
    if psf_size <= 0 or int(psf_size) != psf_size or psf_size % 2 != 1:
        raise ValueError("psf_size must be a positive odd integer.")
    half_size = int((psf_size - 1) / 2)
    over_size = psf_size * factor + 1
    ny, nx = source_image_shape(source)
    flux_ratio = np.array(source.gaia["tess_flux_ratio"])
    x_shift = np.array(source.gaia[f"sector_{source.sector}_x"])
    y_shift = np.array(source.gaia[f"sector_{source.sector}_y"])
    x_round = np.round(x_shift).astype(int)
    y_round = np.round(y_shift).astype(int)
    left = np.clip(x_round - half_size, 0, nx)
    right = np.clip(x_round + half_size + 1, 0, nx)
    down = np.clip(y_round - half_size, 0, ny)
    up = np.clip(y_round + half_size + 1, 0, ny)
    x_p = np.arange(nx)
    y_p = np.arange(ny)
    coord = np.arange(nx * ny).reshape(ny, nx)
    xx, yy = np.meshgrid(
        np.arange(nx) - (nx - 1) / 2,
        np.arange(ny) - (ny - 1) / 2,
    )
    if _is_full_frame_source(source):
        bg_dof = 6
        A = np.zeros((nx * ny, over_size ** 2 + bg_dof))
        A[:, -1] = np.ones(nx * ny)
        A[:, -2] = yy.flatten()
        A[:, -3] = xx.flatten()
        A[:, -4] = source.mask.data.flatten()
        A[:, -5] = (source.mask.data * xx).flatten()
        A[:, -6] = (source.mask.data * yy).flatten()
    else:
        bg_dof = 3
        A = np.zeros((nx * ny, over_size ** 2 + bg_dof))
        A[:, -1] = np.ones(nx * ny)
        A[:, -2] = yy.flatten()
        A[:, -3] = xx.flatten()
    star_info = []
    for i in range(len(source.gaia)):
        x_psf, x_residual = _psf_axis_samples(x_p[left[i]:right[i]], x_shift[i], factor, over_size)
        y_psf, y_residual = _psf_axis_samples(y_p[down[i]:up[i]], y_shift[i], factor, over_size)
        x_psf, y_psf = np.meshgrid(x_psf, y_psf)
        a = np.array(x_psf + y_psf * over_size, dtype=np.int64).flatten()
        index = coord[down[i]:up[i], left[i]:right[i]]
        A[np.repeat(index, 4), np.array([a, a + 1, a + over_size, a + over_size + 1]).flatten(order="F")] +=             flux_ratio[i] * bilinear(x_residual, y_residual, repeat=len(a))
        star_info.append((index, a, flux_ratio[i] * bilinear(x_residual, y_residual)))
    coord_ = np.arange(over_size) - over_size // 2
    x_coord, y_coord = np.meshgrid(coord_, coord_)
    variance = psf_size
    dist = (1 - np.exp(-0.5 * (x_coord ** 4 + y_coord ** 4) / variance ** 4)) * edge_compression
    A_mod = np.diag(dist.flatten())
    A_mod = np.concatenate((A_mod, np.zeros((over_size ** 2, bg_dof))), axis=-1)
    A = np.append(A, A_mod, axis=0)
    return A, star_info, over_size, x_round, y_round


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_tess_cutout(path, bin_hours=3.0, min_frames_per_bin=3):
    """Read a TESScut FITS file and average quality-selected rows in time bins."""
    with fits.open(path) as hdul:
        data = hdul[1].data
        wcs = WCS(hdul[2].header).celestial
        sector = int(hdul[0].header.get("SECTOR", hdul[1].header.get("SECTOR", 0)))
        prebinned = bool(hdul[0].header.get("PREBIN", hdul[0].header.get("PREBINNED", False)))
        use = (data["QUALITY"] == 0) & np.isfinite(data["TIME"])
        flux = data["FLUX"][use].astype("f4")
        if "TIMECORR" in data.columns.names:
            time = np.asarray(data["TIME"][use] - data["TIMECORR"][use], float)
        else:
            time = np.asarray(data["TIME"][use], float)
    if not len(time):
        raise ValueError("no quality-selected finite exposures")
    if prebinned:
        binned_time = np.asarray(time, dtype=float)
        binned_flux = np.asarray(flux, dtype="f4")
        groups = np.arange(len(time))
    else:
        bin_index = np.floor((time - time.min()) * 24.0 / bin_hours).astype(int)
        groups = [g for g in np.unique(bin_index) if np.count_nonzero(bin_index == g) >= min_frames_per_bin]
        binned_time = np.array([time[bin_index == g].mean() for g in groups])
        binned_flux = np.array([flux[bin_index == g].mean(axis=0) for g in groups], dtype="f4")
    meta = {
        "rows_read": int(use.size),
        "rows_quality_selected": int(use.sum()),
        "bins": int(len(groups)),
        "bin_hours": float(bin_hours),
        "min_frames_per_bin": int(min_frames_per_bin),
        "prebinned_input": bool(prebinned),
        "sector": sector,
        "cutout_shape": [int(x) for x in flux.shape[-2:]],
    }
    return binned_flux, binned_time, wcs, meta


def query_radius_deg(size, pixel_arcsec=21.0, halo=MODEL_CATALOG_HALO):
    if isinstance(size, (tuple, list, np.ndarray)):
        ny, nx = float(size[0]), float(size[1])
        half_diagonal_px = 0.5 * float(np.hypot(ny, nx))
    else:
        half_diagonal_px = float(size) / np.sqrt(2.0)
    return float((half_diagonal_px + np.sqrt(2.0) * halo) * pixel_arcsec / 3600.0)


def query_gaia_mast_mirror(center, radius_deg):
    """Query the MAST Gaia DR3 mirror and reshape to the ESA cone-result schema."""
    from astroquery.mast import Catalogs  # noqa: PLC0415

    raw = Catalogs.query_region(center, radius=radius_deg * u.deg, catalog="GaiaDR3")
    lower = {name.lower(): name for name in raw.colnames}
    columns = {}
    for col in GAIA_COLUMNS:
        src = lower.get(col.lower())
        columns[col] = raw[src] if src is not None else np.full(len(raw), np.nan)
    return Table(columns)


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
    try:
        Gaia.ROW_LIMIT = -1
        Gaia.MAIN_GAIA_TABLE = "gaiadr3.gaia_source"
        result = Gaia.cone_search_async(center, radius=radius * u.deg, columns=GAIA_COLUMNS).get_results()
    except Exception:
        # ESA archive outages (e.g. maintenance windows) must not halt scans:
        # fall back to the MAST Gaia DR3 mirror, which serves the same catalog.
        result = query_gaia_mast_mirror(center, radius)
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
    ny, nx = (int(x) for x in flux.shape[1:])
    size = nx if nx == ny else (ny, nx)
    center_xy = np.array([[(nx - 1) / 2, (ny - 1) / 2]])
    center = SkyCoord(*wcs.all_pix2world(center_xy, 0)[0], unit=u.deg, frame="icrs")
    catalog = query_gaia(center, flux.shape[1:], cache_path=gaia_cache)
    gaia = prepare_gaia_table(catalog, wcs, time, meta["sector"], flux.shape[1:])
    mask = np.ma.masked_array(np.ones(flux.shape[1:]), mask=persistent_bad_pixels(flux))
    quality = np.zeros(len(time), dtype=np.int32)
    source = CutoutSource(size=size, sector=meta["sector"], time=time, flux=flux,
                          quality=quality, mask=mask, gaia=gaia)
    meta.update(
        gaia_rows=int(len(gaia)),
        center_ra=float(center.ra.deg),
        center_dec=float(center.dec.deg),
        query_radius_deg=query_radius_deg(flux.shape[1:]),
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
    a, _, over_size, _, _ = get_psf_matrix(source, psf_size=psf_size, factor=factor)
    pixel_rows = int(np.prod(source_image_shape(source)))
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
