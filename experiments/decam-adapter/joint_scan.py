"""Joint multi-night scan: combine all epochs across nights in one scan.

Detection statistic is the z-capped equal-weight combination, so frames from
different nights stack directly. The multi-day baseline collapses the
intra-night velocity degeneracy: position at the reference epoch plus one
velocity vector predicts all frames. Linear approximation only — parallax
curvature is sub-pixel beyond ~80 AU over 2-day baselines; the
distance-parameterized refinement belongs to the production driver.
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scan_series import load_series, frame_times_days, prepare_decam_frames, static_source_mask
from scan_robust import scan_robust_gpu
from scipy.ndimage import binary_dilation


def prepare_night(series_dir):
    residuals, metas, band = load_series(series_dir)
    tau, ref = frame_times_days(metas)
    cube = np.load(Path(series_dir) / "residual-cube.npz")["cube"]
    probe = residuals[0][128:384, 128:384]
    noise0 = float(np.median(np.abs(probe - np.median(probe))) * 1.4826)
    mask = static_source_mask(cube, noise0, threshold_noise=60.0)
    mar = np.nanmean(np.abs(residuals), axis=0)
    mask &= ~binary_dilation(mar > 2.0 * np.nanmedian(mar), iterations=2)
    num, ivar, w, scales = prepare_decam_frames(residuals, static_mask=mask)
    return num, ivar, tau, ref, mask


def combine_nights(night_dirs):
    """Concatenate per-night numerator/ivar frames onto one time axis.

    Requires each night's cutout pixel grid be on the same sky position with
    the same size; cross-night WCS differences are sub-pixel because each
    night is reprojected onto its own first epoch at the same sky center —
    validate before relying (residual misalignment shifts all positions of a
    night coherently and degrades deep stacks).
    """
    nums, ivars, taus = [], [], []
    for d in night_dirs:
        num, ivar, tau, ref, mask = prepare_night(d)
        nums.append(num)
        ivars.append(ivar)
        taus.append(tau + ref)  # absolute jd
    ref0 = np.median(np.concatenate(taus))
    tau_all = np.concatenate(taus) - ref0
    num_all = np.concatenate(nums, axis=0)
    ivar_all = np.concatenate(ivars, axis=0)
    weights = np.ones(num_all.shape[0])
    return num_all, ivar_all, weights, tau_all
