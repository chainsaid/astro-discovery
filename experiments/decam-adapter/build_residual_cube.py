"""Build a time x H x W residual cube from a DECam cutout series.

Reprojects every epoch cutout onto the first epoch's pixel grid (affine
resampling via the per-epoch WCS), then subtracts the per-pixel median
across epochs — the static sky. Movers and transients survive in the
residuals; this is the DECam analog of the TESS Gaia-residual cube the
scan machinery consumes.

Usage: python build_residual_cube.py <series-dir> [--out cube.npz]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from astropy.wcs import WCS
from scipy.ndimage import map_coordinates


def reproject_to_reference(cutout, wcs_src, wcs_ref, shape_ref):
    """Resample cutout onto the reference grid. Edge-fill with nan."""
    ny, nx = shape_ref
    yy, xx = np.mgrid[0:ny, 0:nx]
    ra, dec = wcs_ref.all_pix2world(xx, yy, 0)
    xs, ys = wcs_src.all_world2pix(ra, dec, 0)
    # source coords are relative to the full CCD; the cutout origin must be
    # subtracted by the caller-encoded offset — handled upstream by embedding
    # origin into a shifted WCS. Here xs/ys are already cutout-local.
    return map_coordinates(cutout.astype(np.float64), [ys, xs], order=0, mode="constant", cval=np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("series_dir", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    out = args.out or args.series_dir / "residual-cube.npz"
    if out.suffix != ".npz":
        out = out.with_suffix(out.suffix + ".npz") if out.suffix else Path(str(out) + ".npz")
    index = json.loads((args.series_dir / "series-index.json").read_text())
    print(f"series epochs: {len(index)}")
    frames, metas = [], []
    for meta in index:
        npz = args.series_dir / f"cutout-{meta['date_obs'][:19].replace(':', '').replace(' ', 'T')}-{meta['archive_filename'].split('/')[-1].replace('.fits.fz', '')}.npz"
        if not npz.exists():
            print("missing cutout file:", npz.name)
            continue
        cut = np.load(npz)["cutout"]
        import re as _re
        keep = _re.compile(r'^(CRPIX[12]|CRVAL[12]|CD[12]_[12]|CTYPE[12]|CUNIT[12]|PV[12]_\d+|NAXIS[12]?|LTV[12]|RADESYS|EQUINOX)$')
        # only geometric WCS keys survive json round-trip cleanly; commentary
        # cards carry newlines that breaks header reconstruction
        hdr = {k: v for k, v in meta["wcs_header"].items() if keep.match(k)}
        x0, y0 = meta["cutout_origin_in_ccd"]
        # shift CRPIX so the WCS expresses cutout-local pixel coordinates
        hdr = dict(hdr)
        hdr["CRPIX1"] = float(hdr["CRPIX1"]) - x0
        hdr["CRPIX2"] = float(hdr["CRPIX2"]) - y0
        frames.append((cut, WCS(hdr)))
        metas.append(meta)
    if len(frames) < 3:
        print("need >=3 epochs for a meaningful median")
        return
    ref_cut, ref_wcs = frames[0]
    shape = ref_cut.shape
    cube = np.full((len(frames),) + shape, np.nan, dtype=np.float32)
    cube[0] = ref_cut
    for i, (cut, wcs) in enumerate(frames[1:], 1):
        cube[i] = reproject_to_reference(cut, wcs, ref_wcs, shape)
        print(f"reprojected epoch {i}: finite {np.isfinite(cube[i]).mean() * 100:.0f}%")

    # Drop epochs whose footprint does not overlap the reference grid. This
    # happens when a series mixes different mosaic CCDs (target drifted across
    # a chip boundary between exposures): the reprojection is honestly all-NaN
    # and the frame would otherwise poison the median/noise statistics.
    finite_frac = np.isfinite(cube).mean(axis=(1, 2))
    keep = np.where(finite_frac > 0.5)[0]
    if len(keep) < len(frames):
        dropped = len(frames) - len(keep)
        print(f"dropping {dropped} non-overlapping epochs (finite<50%)")
        cube = cube[keep]
        metas = [metas[i] for i in keep]
        frames = [frames[i] for i in keep]

    # single-filter subset: mixing bandpasses mixes star colors and breaks the
    # static-sky assumption. Prefer the filter with the most epochs.
    from collections import Counter
    bandcounts = Counter(m["filter"] for m in metas)
    band = bandcounts.most_common(1)[0][0]
    sel = [i for i, m in enumerate(metas) if m["filter"] == band]
    print(f"filter subset: {band} -> {len(sel)}/{len(metas)} epochs")
    if len(sel) < 3:
        # with one or two epochs the cross-epoch median is the frames
        # themselves: residuals collapse to zero or pairwise noise and every
        # finite pixel counts as valid — a garbage cube that looks clean.
        print(f"aborting: need >=3 epochs in one filter, have {len(sel)} in {band}")
        # remove any stale cube at the output path: leaving it in place would
        # hand a downstream consumer the previous run's result as this one's
        out.unlink(missing_ok=True)
        return
    cube = cube[sel]
    metas = [metas[i] for i in sel]
    # per-frame sky subtraction and exposure-time scaling so the cross-epoch
    # median compares like with like
    for i in range(len(cube)):
        frame = cube[i]
        sky = np.nanmedian(frame)
        cube[i] = (frame - sky) / float(metas[i]["exptime"])
    # photometric scaling: seeing/transparency differences leave star-flux
    # scale mismatches that dominate subtraction residuals. estimate each
    # frame's flux scale against the all-frame median from aperture sums at
    # bright pixels (robust to seeing unlike peak ratios) and rescale.
    with np.errstate(all="ignore"):
        med0 = np.nanmedian(cube, axis=0)
    bright = np.nanpercentile(med0[np.isfinite(med0)], 99.5)
    yy, xx = np.where(med0 > bright)
    step = max(1, len(yy) // 60)
    scales = np.ones(len(cube))
    for i in range(len(cube)):
        ratios = []
        for y, x in zip(yy[::step], xx[::step]):
            y0, y1 = max(0, y - 2), y + 3
            x0, x1 = max(0, x - 2), x + 3
            pf = cube[i][y0:y1, x0:x1]
            pm = med0[y0:y1, x0:x1]
            if np.all(np.isfinite(pf)) and np.nansum(pm) > 0:
                ratios.append(np.nansum(pf) / np.nansum(pm))
        if len(ratios) >= 5:
            scales[i] = float(np.median(ratios))
    print("photometric frame scales:", np.round(scales, 3).tolist())
    for i in range(len(cube)):
        if scales[i] > 0:
            cube[i] = cube[i] / scales[i]
    with np.errstate(all="ignore"):
        median_sky = np.nanmedian(cube, axis=0)
    residuals = cube - median_sky[None, :, :]
    valid = np.isfinite(residuals).all(axis=0)
    print(f"fully-covered pixels: {valid.mean() * 100:.0f}%")
    # residual noise per epoch (robust, central region)
    ny, nx = shape
    core = np.s_[ny // 4: 3 * ny // 4, nx // 4: 3 * nx // 4]
    for i, meta in enumerate(metas):
        r = residuals[i][core]
        r = r[np.isfinite(r)]
        mad = np.median(np.abs(r - np.median(r))) * 1.4826
        print(f"epoch {i} {meta['date_obs'][:10]} {meta['filter']}: residual MAD-std {mad:.2f} ADU (sky sigma {meta['skysigma']:.1f})")
    np.savez_compressed(out, residuals=residuals, cube=cube, valid_mask=valid,
                      epochs=np.array([m["date_obs"][:19] for m in metas]))
    print("wrote", out)


if __name__ == "__main__":
    main()
