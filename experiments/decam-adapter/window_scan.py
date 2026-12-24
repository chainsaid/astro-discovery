"""Windowed scan driver: deep static reference + scan-frame subset selection.

Production architecture validated by data reconnaissance: the static sky
median should use ALL same-filter frames ever taken of the pointing (noise
of the median falls as frames accumulate; the sky does not move), while the
moving-object scan uses only frames inside a compact time window (object
motion must remain linear-ish and inside the cutout). build_residual_cube
already medians across every frame in the series; this driver selects the
scan subset by date window after loading the cube.
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scan_series import prepare_decam_frames, static_source_mask
from scan_robust import scan_robust_gpu
from scipy.ndimage import binary_dilation


def load_window(series_dir, date_min=None, date_max=None):
    """Load residual cube, selecting scan frames within an inclusive date window.
    Also returns the full-series residuals: persistent-artifact statistics need
    every frame, not just the sparse window subset."""
    series_dir = Path(series_dir)
    import json
    cube_data = np.load(series_dir / "residual-cube.npz")
    residuals = cube_data["residuals"]
    cube = cube_data["cube"]
    index = json.loads((series_dir / "series-index.json").read_text())
    from collections import Counter
    band = Counter(m["filter"] for m in index).most_common(1)[0][0]
    metas = [m for m in index if m["filter"] == band]
    # residuals/cube frame order follows the builder's single-filter order
    sel = [i for i, m in enumerate(metas)
           if (date_min is None or m["date_obs"][:10] >= date_min)
           and (date_max is None or m["date_obs"][:10] <= date_max)]
    return residuals[sel], cube, [metas[i] for i in sel], band, residuals


def window_tau(metas):
    from astropy.time import Time
    times = Time([m["date_obs"].replace(" ", "T")[:19] for m in metas], format="isot", scale="utc")
    jd = times.jd
    return jd - np.median(jd), float(np.median(jd))


def prepare_window(residuals, cube, all_residuals):
    probe = residuals[0][128:384, 128:384]
    noise0 = float(np.median(np.abs(probe - np.median(probe))) * 1.4826)
    mask = static_source_mask(cube, noise0, threshold_noise=60.0)
    mar = np.nanmean(np.abs(all_residuals), axis=0)
    mask &= ~binary_dilation(mar > 2.0 * np.nanmedian(mar), iterations=2)
    return prepare_decam_frames(residuals, static_mask=mask), mask
