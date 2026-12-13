"""Experimental blind followup on a union of overlapping TESS CCD cutouts.

Work on the original detector grid, with no interpolation between cutouts.
Each retained bin of original exposures occupies one plane. At overlapping
pixels prefer the cutout whose edge is farther away, never its measured flux.
A single matched-filter trajectory can then move across cutout boundaries.
"""
from dataclasses import dataclass
from pathlib import PurePath
import re
import warnings

import numpy as np
from astropy.io import fits

from gaia_starfield import tess_bin_groups
from matched_filter_scan import prepare_matched_filter_frames


_FFI_ID = re.compile(r"tess(\d{13})-s(\d{4})-(\d)-(\d)-")


def _original_exposure_id(filename, detector):
    # Some TESScut files populate every CADENCENO with zero. The FFI name
    # carries a UTC observation start and CCD; ignore the reduction version.
    match = _FFI_ID.match(PurePath(str(filename).strip()).name)
    if match is None or tuple(map(int, match.groups()[1:])) != detector:
        raise ValueError(f"missing or inconsistent original TESS FFI identity: {filename!r}")
    return int(match[1])


@dataclass(frozen=True)
class DetectorTile:
    key: str
    detector: tuple
    origin_xy: tuple
    wcs: object
    cadence_groups: tuple
    times: np.ndarray
    residuals: np.ndarray


@dataclass(frozen=True)
class DetectorUnion:
    wcs: object
    cadence_groups: tuple
    times: np.ndarray
    residuals: np.ndarray


def read_tile_lineage(path, bin_hours, retained, expected_times):
    """Recover original CCD pixels and cadence membership from a bound FITS."""
    with fits.open(path, memmap=True) as hdul:
        header = hdul[1].header
        data = hdul[1].data
        primary = hdul[0].header
        if (primary.get("TIMESYS"), primary.get("BJDREFI"), primary.get("BJDREFF")) != ("TDB", 2457000, 0):
            raise ValueError("cross-tile search requires TESS TDB/BTJD timestamps")
        if any(axis not in header for axis in ("1CRV5P", "2CRV5P", "1CRP5P", "2CRP5P", "1CDL5P", "2CDL5P")):
            raise ValueError("missing physical pixel origin in the TESScut FITS")
        if any(header[f"{axis}CDL5P"] != 1 for axis in (1, 2)):
            raise ValueError("physical detector pixels are not unit spaced")
        origin = tuple(header[f"{axis}CRV5P"] + 1 - header[f"{axis}CRP5P"] for axis in (1, 2))
        if not all(float(value).is_integer() for value in origin):
            raise ValueError("detector origin is not aligned to integer pixels")
        detector = tuple(int(primary[name]) for name in ("SECTOR", "CAMERA", "CCD"))
        if any(value <= 0 for value in detector):
            raise ValueError("invalid TESS detector identity")
        use = (data["QUALITY"] == 0) & np.isfinite(data["TIME"])
        times = np.asarray(data["TIME"][use] - data["TIMECORR"][use], dtype=float)
        serials = np.array([_original_exposure_id(name, detector) for name in data["FFI_FILE"][use]], dtype=np.int64)
        if len(np.unique(serials)) != len(serials):
            raise ValueError("duplicate original FFI rows in a TESS cutout")
    groups = tess_bin_groups(times, bin_hours)
    selected = [indices for indices, keep in zip(groups, retained, strict=True) if keep]
    actual = np.array([times[indices].mean() for indices in selected])
    if not np.array_equal(actual, expected_times):
        raise ValueError("cadence membership does not match reconstructed scan times")
    membership = tuple(tuple(sorted(map(int, serials[indices]))) for indices in selected)
    return detector, tuple(map(int, origin)), membership


def _verify_translation(reference, tile):
    if reference.wcs.has_distortion or tile.wcs.has_distortion:
        raise ValueError("cross-tile search does not support distorted detector WCS")
    ny, nx = tile.residuals.shape[1:]
    x, y = np.meshgrid(np.linspace(0, nx - 1, 3), np.linspace(0, ny - 1, 3))
    rx, ry = reference.wcs.world_to_pixel_values(*tile.wcs.pixel_to_world_values(x, y))
    dx, dy = np.asarray(tile.origin_xy) - reference.origin_xy
    if not (np.allclose(rx, x + dx, rtol=0, atol=0.05) and np.allclose(ry, y + dy, rtol=0, atol=0.05)):
        raise ValueError(f"{tile.key}: WCS is inconsistent with physical detector translation")


def _register_cadences(tiles):
    times = {}
    original = {}
    for tile in tiles:
        if (tile.residuals.ndim != 3 or len(tile.times) == 0
                or len(tile.cadence_groups) != len(tile.times) or len(tile.residuals) != len(tile.times)
                or not np.isfinite(tile.times).all() or np.any(np.diff(tile.times) <= 0)
                or len(set(tile.cadence_groups)) != len(tile.cadence_groups)):
            raise ValueError(f"{tile.key}: invalid scan time or cadence grid")
        for group, tm in zip(tile.cadence_groups, tile.times):
            if not group or group[0] < 0 or tuple(sorted(set(group))) != group:
                raise ValueError(f"{tile.key}: invalid original cadence IDs")
            for cadence in group:
                if original.setdefault(cadence, group) != group:
                    raise ValueError("partially overlapping cadence bins; rebin on a shared raw-exposure grid")
            if abs(times.setdefault(group, float(tm)) - tm) > 2e-7:
                raise ValueError("same original cadences have different corrected times")
    groups = tuple(sorted(times))
    tm = np.array([times[group] for group in groups])
    if len(tm) < 2 or np.any(np.diff(tm) <= 0):
        raise ValueError("union must contain at least two distinct, ordered bin times")
    return groups, tm


def assemble_union(tiles, *, padding=1, max_voxels=24_000_000):
    """Align unique bins and residual pixels; fail rather than overlap exposures."""
    if not tiles or padding < 1:
        raise ValueError("cross-tile search needs input tiles and at least one guard pixel")
    ordered = sorted(tiles, key=lambda tile: (tile.origin_xy, tile.key))
    reference = ordered[0]
    if any(tile.detector != reference.detector for tile in ordered):
        raise ValueError("only a single TESS detector per union is supported")
    groups, times = _register_cadences(ordered)
    for tile in ordered:
        _verify_translation(reference, tile)
    x0 = min(t.origin_xy[0] for t in ordered) - padding
    y0 = min(t.origin_xy[1] for t in ordered) - padding
    width = max(t.origin_xy[0] + t.residuals.shape[2] for t in ordered) - x0 + padding
    height = max(t.origin_xy[1] + t.residuals.shape[1] for t in ordered) - y0 + padding
    if len(times) * height * width > max_voxels:
        raise ValueError("detector union exceeds voxel limit; use a smaller bounded sky field")
    output = np.full((len(times), height, width), np.nan)
    best_edge = np.full(output.shape, -1, dtype=np.int32)
    bin_index = {group: index for index, group in enumerate(groups)}
    for tile in ordered:
        ox, oy = tile.origin_xy[0] - x0, tile.origin_xy[1] - y0
        ny, nx = tile.residuals.shape[1:]
        yy, xx = np.ogrid[:ny, :nx]
        edge = np.minimum(np.minimum(xx, nx - 1 - xx), np.minimum(yy, ny - 1 - yy))
        for cadence_group, source in zip(tile.cadence_groups, tile.residuals):
            i = bin_index[cadence_group]
            priority = best_edge[i, oy:oy + ny, ox:ox + nx]
            destination = output[i, oy:oy + ny, ox:ox + nx]
            use = (edge > priority) & np.isfinite(source)
            destination[use] = source[use]
            priority[use] = edge[use]
    if not np.isfinite(output).any(axis=(1, 2)).all():
        raise ValueError("a retained cadence bin has no usable union pixels")
    wcs = reference.wcs.deepcopy()
    wcs.wcs.crpix += np.asarray(reference.origin_xy) - [x0, y0]
    return DetectorUnion(wcs, groups, times, output)


def prepare_union_likelihood(residuals, times, filter_sigma):
    # The guard and uncovered gaps are deliberately all-NaN. Missing centers
    # must not gain nonzero weight through Gaussian filtering of their neighbors.
    valid = np.isfinite(residuals)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        numerator, ivar, weights, _, meta = prepare_matched_filter_frames(
            residuals, times, filter_sigma=filter_sigma,
        )
    numerator[~valid] = 0
    ivar[~valid] = 0
    if not np.isfinite(weights).all() or np.sum(weights) <= 0:
        raise ValueError("union has invalid frame-quality weights")
    return numerator, ivar, weights, meta
