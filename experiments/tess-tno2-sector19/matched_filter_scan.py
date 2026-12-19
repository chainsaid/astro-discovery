"""Gaussian matched-filter shift-and-stack scanning for TESS residuals.

The statistic is the inverse-variance weighted amplitude of a Gaussian source
under the approximation that cleaned residual pixels are independent.  Temporal
subtraction correlates the frames, so random-path/local statistics are still
reported as empirical calibration rather than treated as a formal all-sky
false-alarm probability.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from numba import njit, prange
from scipy.ndimage import correlate1d

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import blind_search
import pilot
from astro_discovery.mining.instruments import load_instrument
from gaia_pilot import load_residuals, quality_bins
from gaia_starfield import EPSF_SOLVER_RANK_REVEALING, EPSF_SOLVERS
from tess_ephemeris import TessEphemeris

TESS_INSTRUMENT = load_instrument("tess")


def gaussian_kernel1d(sigma=0.8, radius=None):
    if sigma <= 0:
        raise ValueError("matched-filter sigma must be positive")
    radius = int(np.ceil(3.0 * sigma)) if radius is None else int(radius)
    x = np.arange(-radius, radius + 1, dtype=float)
    return np.exp(-0.5 * (x / float(sigma))**2)


def separable_convolve2d(image, kernel1d):
    out = correlate1d(image, kernel1d, axis=0, mode="constant", cval=0.0)
    return correlate1d(out, kernel1d, axis=1, mode="constant", cval=0.0)


def prepare_matched_filter_frames(residuals, tm, filter_sigma=0.8, clip_sigma=8.0, mask_sigma=20.0):
    """Return per-frame Gaussian-filter numerator and inverse-variance images.

    For independent pixel noise variance scale^2 and a source profile K,
    numerator = convolve(f/scale^2, K) and inverse_variance =
    convolve(1/scale^2, K^2).  Their ratio is the source amplitude, and the
    inverse variance of that amplitude is inverse_variance.  Frame-quality
    weights multiply both images.  Strong clipped/masked residuals have zero
    inverse variance rather than being treated as zero flux.
    """
    sub, scale, frame_weights = pilot.clean(residuals, tm)
    raw = np.asarray(sub, dtype=float)
    scale = np.maximum(np.asarray(scale, dtype=float), 1e-12)
    valid = np.isfinite(raw) & np.isfinite(scale) & (scale > 0.0)
    if mask_sigma > 0:
        valid &= np.abs(raw) < float(mask_sigma) * scale
    clipped = np.clip(raw, -float(clip_sigma) * scale, float(clip_sigma) * scale)
    inverse_pixel_variance = np.where(valid, 1.0 / scale**2, 0.0)
    weighted_flux = np.where(valid, clipped / scale**2, 0.0)
    kernel = gaussian_kernel1d(filter_sigma)
    kernel_squared = kernel**2
    numerator = np.empty_like(weighted_flux, dtype=np.float64)
    inverse_variance = np.empty_like(inverse_pixel_variance, dtype=np.float64)
    for i in range(len(numerator)):
        numerator[i] = separable_convolve2d(weighted_flux[i], kernel) * frame_weights[i]
        inverse_variance[i] = separable_convolve2d(inverse_pixel_variance[i], kernel_squared) * frame_weights[i]
    return (
        np.ascontiguousarray(numerator, dtype=np.float64),
        np.ascontiguousarray(inverse_variance, dtype=np.float64),
        np.ascontiguousarray(frame_weights, dtype=np.float64),
        scale,
        {
            "filter_sigma_px": float(filter_sigma),
            "kernel_radius_px": int((len(kernel) - 1) // 2),
            "clip_sigma": float(clip_sigma),
            "mask_sigma": float(mask_sigma),
        },
    )


@njit(parallel=True, cache=True)
def scan_exact_matched_velocities(numerator, inverse_variance, weights, tau, vxs, vys, dx_offsets, dy_offsets, margin):
    """Scan exact curved paths and report the best raw matched-filter S/N per velocity."""
    nt, ny, nx = numerator.shape
    nv = len(vxs)
    numerator_flat = numerator.ravel()
    inverse_variance_flat = inverse_variance.ravel()
    out = np.empty((nv, 6), dtype=np.float64)
    height = ny - 2 * margin
    width = nx - 2 * margin
    total_weight = np.sum(weights)
    required_weight = 0.9 * total_weight
    for iv in prange(nv):
        best_snr = np.nan
        best_mean = np.nan
        best_iv = np.nan
        best_coverage = np.nan
        best_pixel = 0
        vx = vxs[iv]
        vy = vys[iv]
        for oy in range(height):
            y = oy + margin
            for ox in range(width):
                x = ox + margin
                num_sum = 0.0
                iv_sum = 0.0
                coverage = 0.0
                for i in range(nt):
                    sx = x + vx * tau[i] + dx_offsets[i, iv]
                    sy = y + vy * tau[i] + dy_offsets[i, iv]
                    x0 = int(np.floor(sx))
                    y0 = int(np.floor(sy))
                    if x0 < 0 or y0 < 0 or x0 + 1 >= nx or y0 + 1 >= ny:
                        continue
                    fx = sx - x0
                    fy = sy - y0
                    base00 = (i * ny + y0) * nx + x0
                    base01 = base00 + 1
                    base10 = base00 + nx
                    base11 = base10 + 1
                    w00 = (1.0 - fx) * (1.0 - fy)
                    w01 = fx * (1.0 - fy)
                    w10 = (1.0 - fx) * fy
                    w11 = fx * fy
                    iv_frame = (w00 * inverse_variance_flat[base00] + w01 * inverse_variance_flat[base01] +
                                w10 * inverse_variance_flat[base10] + w11 * inverse_variance_flat[base11])
                    if iv_frame > 0.0:
                        coverage += weights[i]
                        num_sum += (w00 * numerator_flat[base00] + w01 * numerator_flat[base01] +
                                    w10 * numerator_flat[base10] + w11 * numerator_flat[base11])
                        iv_sum += iv_frame
                if coverage >= required_weight and iv_sum > 0.0:
                    mean = num_sum / iv_sum
                    snr = num_sum / np.sqrt(iv_sum)
                    if not np.isfinite(best_snr) or snr > best_snr:
                        best_snr = snr
                        best_mean = mean
                        best_iv = iv_sum
                        best_coverage = coverage / total_weight
                        best_pixel = oy * width + ox
        out[iv, 0] = best_snr
        out[iv, 1] = best_pixel % width + margin
        out[iv, 2] = best_pixel // width + margin
        out[iv, 3] = best_mean
        out[iv, 4] = best_iv
        out[iv, 5] = best_coverage
    return out


@njit(parallel=True, cache=True)
def fixed_position_exact_matched_values(numerator, inverse_variance, weights, tau, x, y, vxs, vys, dx_offsets, dy_offsets):
    """Matched-filter S/N at one reference position for every exact velocity trial."""
    nt, ny, nx = numerator.shape
    nv = len(vxs)
    numerator_flat = numerator.ravel()
    inverse_variance_flat = inverse_variance.ravel()
    out = np.empty((nv, 4), dtype=np.float64)
    total_weight = np.sum(weights)
    required_weight = 0.9 * total_weight
    for iv in prange(nv):
        num_sum = 0.0
        iv_sum = 0.0
        coverage = 0.0
        vx = vxs[iv]
        vy = vys[iv]
        for i in range(nt):
            sx = x + vx * tau[i] + dx_offsets[i, iv]
            sy = y + vy * tau[i] + dy_offsets[i, iv]
            x0 = int(np.floor(sx))
            y0 = int(np.floor(sy))
            if x0 < 0 or y0 < 0 or x0 + 1 >= nx or y0 + 1 >= ny:
                continue
            fx = sx - x0
            fy = sy - y0
            base00 = (i * ny + y0) * nx + x0
            base01 = base00 + 1
            base10 = base00 + nx
            base11 = base10 + 1
            w00 = (1.0 - fx) * (1.0 - fy)
            w01 = fx * (1.0 - fy)
            w10 = (1.0 - fx) * fy
            w11 = fx * fy
            iv_frame = (w00 * inverse_variance_flat[base00] + w01 * inverse_variance_flat[base01] +
                        w10 * inverse_variance_flat[base10] + w11 * inverse_variance_flat[base11])
            if iv_frame > 0.0:
                coverage += weights[i]
                num_sum += (w00 * numerator_flat[base00] + w01 * numerator_flat[base01] +
                            w10 * numerator_flat[base10] + w11 * numerator_flat[base11])
                iv_sum += iv_frame
        if coverage >= required_weight and iv_sum > 0.0:
            mean = num_sum / iv_sum
            out[iv, 0] = num_sum / np.sqrt(iv_sum)
            out[iv, 1] = mean
            out[iv, 2] = coverage / total_weight
            out[iv, 3] = iv_sum
        else:
            out[iv, 0] = np.nan
            out[iv, 1] = np.nan
            out[iv, 2] = coverage / total_weight
            out[iv, 3] = iv_sum
    return out


@njit(cache=True)
def single_trial_matched_map(numerator, inverse_variance, weights, tau, vx, vy, dx, dy, margin):
    """Raw matched-filter S/N, amplitude, and coverage maps for one curved path."""
    nt, ny, nx = numerator.shape
    numerator_flat = numerator.ravel()
    inverse_variance_flat = inverse_variance.ravel()
    height = ny - 2 * margin
    width = nx - 2 * margin
    total_weight = np.sum(weights)
    required_weight = 0.9 * total_weight
    snr_map = np.full((ny, nx), np.nan, dtype=np.float64)
    mean_map = np.full((ny, nx), np.nan, dtype=np.float64)
    coverage_map = np.zeros((ny, nx), dtype=np.float64)
    for oy in range(height):
        y = oy + margin
        for ox in range(width):
            x = ox + margin
            num_sum = 0.0
            iv_sum = 0.0
            coverage = 0.0
            for i in range(nt):
                sx = x + vx * tau[i] + dx[i]
                sy = y + vy * tau[i] + dy[i]
                x0 = int(np.floor(sx))
                y0 = int(np.floor(sy))
                if x0 < 0 or y0 < 0 or x0 + 1 >= nx or y0 + 1 >= ny:
                    continue
                fx = sx - x0
                fy = sy - y0
                base00 = (i * ny + y0) * nx + x0
                base01 = base00 + 1
                base10 = base00 + nx
                base11 = base10 + 1
                w00 = (1.0 - fx) * (1.0 - fy)
                w01 = fx * (1.0 - fy)
                w10 = (1.0 - fx) * fy
                w11 = fx * fy
                iv_frame = (w00 * inverse_variance_flat[base00] + w01 * inverse_variance_flat[base01] +
                            w10 * inverse_variance_flat[base10] + w11 * inverse_variance_flat[base11])
                if iv_frame > 0.0:
                    coverage += weights[i]
                    num_sum += (w00 * numerator_flat[base00] + w01 * numerator_flat[base01] +
                                w10 * numerator_flat[base10] + w11 * numerator_flat[base11])
                    iv_sum += iv_frame
            coverage_map[y, x] = coverage / total_weight
            if coverage >= required_weight and iv_sum > 0.0:
                mean = num_sum / iv_sum
                mean_map[y, x] = mean
                snr_map[y, x] = num_sum / np.sqrt(iv_sum)
    return snr_map, mean_map, coverage_map


_GPU_KERNEL = r'''
extern "C" __global__ void scan_matched_exact(
    const float* numerator, const float* inverse_variance,
    const float* weights, const float* tau,
    const float* vxs, const float* vys,
    const float* dx_offsets, const float* dy_offsets,
    int nt, int ny, int nx, int nv, int margin,
    float required_weight, float total_weight,
    float* out)
{
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int iv = blockIdx.y;
    int width = nx - 2 * margin;
    int height = ny - 2 * margin;
    int npix = width * height;
    if (iv >= nv || pix >= npix) return;
    int ox = pix % width;
    int oy = pix / width;
    float x = (float)(ox + margin);
    float y = (float)(oy + margin);
    float num_sum = 0.0f;
    float iv_sum = 0.0f;
    float coverage = 0.0f;
    float vx = vxs[iv];
    float vy = vys[iv];
    for (int i = 0; i < nt; i++) {
        float sx = x + vx * tau[i] + dx_offsets[i * nv + iv];
        float sy = y + vy * tau[i] + dy_offsets[i * nv + iv];
        int x0 = (int)floorf(sx);
        int y0 = (int)floorf(sy);
        if (x0 < 0 || y0 < 0 || x0 + 1 >= nx || y0 + 1 >= ny) continue;
        float fx = sx - (float)x0;
        float fy = sy - (float)y0;
        int base00 = (i * ny + y0) * nx + x0;
        int base01 = base00 + 1;
        int base10 = base00 + nx;
        int base11 = base10 + 1;
        float w00 = (1.0f - fx) * (1.0f - fy);
        float w01 = fx * (1.0f - fy);
        float w10 = (1.0f - fx) * fy;
        float w11 = fx * fy;
        float iv_frame = w00 * inverse_variance[base00] + w01 * inverse_variance[base01]
                       + w10 * inverse_variance[base10] + w11 * inverse_variance[base11];
        if (iv_frame > 0.0f) {
            coverage += weights[i];
            num_sum += w00 * numerator[base00] + w01 * numerator[base01]
                     + w10 * numerator[base10] + w11 * numerator[base11];
            iv_sum += iv_frame;
        }
    }
    int offset = (iv * npix + pix) * 4;
    if (coverage >= required_weight && iv_sum > 0.0f) {
        float mean = num_sum / iv_sum;
        out[offset] = num_sum / sqrtf(iv_sum);
        out[offset + 1] = mean;
        out[offset + 2] = iv_sum;
    } else {
        out[offset] = nanf("");
        out[offset + 1] = nanf("");
        out[offset + 2] = nanf("");
    }
    out[offset + 3] = coverage / total_weight;
}
'''


def preload_cuda_libraries():
    """Load pip-bundled CUDA runtime libraries before importing cupy."""
    import ctypes
    import sysconfig

    root = Path(sysconfig.get_paths()["purelib"]) / "nvidia"
    for relative in ("cuda_runtime/lib/libcudart.so.12", "cuda_nvrtc/lib/libnvrtc.so.12"):
        path = root / relative
        if path.exists():
            ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)


_GPU_FIXED_KERNEL = r'''
extern "C" __global__ void fixed_positions_matched_exact(
    const float* numerator, const float* inverse_variance,
    const float* weights, const float* tau, const float* positions,
    const float* vxs, const float* vys,
    const float* dx_offsets, const float* dy_offsets,
    int nt, int ny, int nx, int nv, int npos,
    float* out)
{
    long long work = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)nv * npos;
    if (work >= total) return;
    int iv = (int)(work % nv);
    int ip = (int)(work / nv);
    float x = positions[ip * 2];
    float y = positions[ip * 2 + 1];
    float num_sum = 0.0f;
    float iv_sum = 0.0f;
    float coverage = 0.0f;
    float vx = vxs[iv];
    float vy = vys[iv];
    for (int i = 0; i < nt; i++) {
        float sx = x + vx * tau[i] + dx_offsets[i * nv + iv];
        float sy = y + vy * tau[i] + dy_offsets[i * nv + iv];
        int x0 = (int)floorf(sx);
        int y0 = (int)floorf(sy);
        if (x0 < 0 || y0 < 0 || x0 + 1 >= nx || y0 + 1 >= ny) continue;
        float fx = sx - (float)x0;
        float fy = sy - (float)y0;
        int base00 = (i * ny + y0) * nx + x0;
        int base01 = base00 + 1;
        int base10 = base00 + nx;
        int base11 = base10 + 1;
        float w00 = (1.0f - fx) * (1.0f - fy);
        float w01 = fx * (1.0f - fy);
        float w10 = (1.0f - fx) * fy;
        float w11 = fx * fy;
        float iv_frame = w00 * inverse_variance[base00] + w01 * inverse_variance[base01]
                       + w10 * inverse_variance[base10] + w11 * inverse_variance[base11];
        if (iv_frame > 0.0f) {
            coverage += weights[i];
            num_sum += w00 * numerator[base00] + w01 * numerator[base01]
                     + w10 * numerator[base10] + w11 * numerator[base11];
            iv_sum += iv_frame;
        }
    }
    long long offset = work * 4;
    out[offset] = num_sum;
    out[offset + 1] = iv_sum;
    out[offset + 2] = coverage;
    out[offset + 3] = 0.0f;
}
'''


def fixed_positions_exact_matched_values_gpu(numerator, inverse_variance, weights, tau, positions,
                                             vxs, vys, dx_offsets, dy_offsets):
    """GPU fixed-position path values for one or more reference positions."""
    preload_cuda_libraries()
    import cupy as cp

    positions = np.asarray(positions, dtype=np.float32).reshape(-1, 2)
    numerator32 = cp.asarray(np.ascontiguousarray(numerator, dtype=np.float32))
    ivar32 = cp.asarray(np.ascontiguousarray(inverse_variance, dtype=np.float32))
    weights32 = cp.asarray(np.ascontiguousarray(weights, dtype=np.float32))
    tau32 = cp.asarray(np.ascontiguousarray(tau, dtype=np.float32))
    pos32 = cp.asarray(positions)
    vx32 = cp.asarray(np.ascontiguousarray(vxs, dtype=np.float32))
    vy32 = cp.asarray(np.ascontiguousarray(vys, dtype=np.float32))
    dx32 = cp.asarray(np.ascontiguousarray(dx_offsets, dtype=np.float32))
    dy32 = cp.asarray(np.ascontiguousarray(dy_offsets, dtype=np.float32))
    kernel = cp.RawKernel(_GPU_FIXED_KERNEL, "fixed_positions_matched_exact")
    nt, ny, nx = numerator.shape
    nv = len(vxs)
    npos = len(positions)
    total = nv * npos
    out = cp.empty((total, 4), dtype=cp.float32)
    threads = 256
    blocks = int(np.ceil(total / threads))
    kernel(
        (blocks,), (threads,),
        (numerator32, ivar32, weights32, tau32, pos32, vx32, vy32, dx32, dy32,
         nt, ny, nx, nv, npos, out),
    )
    raw = out.get().reshape(npos, nv, 4).astype(np.float64)
    total_weight = float(np.sum(weights))
    result = np.empty((npos, nv, 4), dtype=np.float64)
    num = raw[:, :, 0]
    ivar = raw[:, :, 1]
    coverage = raw[:, :, 2]
    valid = (coverage >= 0.9 * total_weight) & (ivar > 0.0)
    mean = np.divide(num, ivar, out=np.full_like(num, np.nan), where=ivar > 0.0)
    snr = np.divide(num, np.sqrt(np.maximum(ivar, 1e-30)), out=np.full_like(num, np.nan), where=valid)
    result[:, :, 0] = snr
    result[:, :, 1] = mean
    result[:, :, 2] = coverage / total_weight
    result[:, :, 3] = ivar
    return result


def scan_exact_matched_cube_gpu(numerator, inverse_variance, weights, tau, vxs, vys,
                                dx_offsets, dy_offsets, margin, chunk_size=128):
    """GPU scan retaining the S/N value for every velocity-position trial.

    The full cube is about 216 MiB for the benchmark grid and fits comfortably
    on the T4. Retaining it permits position-specific random-path robust
    normalization instead of a single global temporal-covariance factor.
    """
    preload_cuda_libraries()
    import cupy as cp

    numerator32 = cp.asarray(np.ascontiguousarray(numerator, dtype=np.float32))
    ivar32 = cp.asarray(np.ascontiguousarray(inverse_variance, dtype=np.float32))
    weights32 = cp.asarray(np.ascontiguousarray(weights, dtype=np.float32))
    tau32 = cp.asarray(np.ascontiguousarray(tau, dtype=np.float32))
    dx32 = cp.asarray(np.ascontiguousarray(dx_offsets, dtype=np.float32))
    dy32 = cp.asarray(np.ascontiguousarray(dy_offsets, dtype=np.float32))
    kernel = cp.RawKernel(_GPU_KERNEL, "scan_matched_exact")
    nt, ny, nx = numerator.shape
    width = nx - 2 * margin
    height = ny - 2 * margin
    npix = width * height
    total_weight = float(np.sum(weights))
    required = float(0.9 * total_weight)
    snr_cube = cp.empty((len(vxs), npix), dtype=cp.float32)
    threads = 128
    blocks_x = int(np.ceil(npix / threads))
    for start in range(0, len(vxs), int(chunk_size)):
        stop = min(start + int(chunk_size), len(vxs))
        nvc = stop - start
        vx32 = cp.asarray(np.ascontiguousarray(vxs[start:stop], dtype=np.float32))
        vy32 = cp.asarray(np.ascontiguousarray(vys[start:stop], dtype=np.float32))
        dx_chunk = cp.ascontiguousarray(dx32[:, start:stop])
        dy_chunk = cp.ascontiguousarray(dy32[:, start:stop])
        pix_out = cp.empty((nvc * npix, 4), dtype=cp.float32)
        kernel(
            (blocks_x, nvc), (threads,),
            (numerator32, ivar32, weights32, tau32, vx32, vy32, dx_chunk, dy_chunk,
             nt, ny, nx, nvc, margin, np.float32(required), np.float32(total_weight), pix_out),
        )
        snr_cube[start:stop, :] = pix_out.reshape(nvc, npix, 4)[:, :, 0]
        del pix_out
    return snr_cube


def _nanmedian_robust(arr, axis=None):
    """cupy nanmedian with numpy fallback. cupy 13.x sort raises
    ZeroDivisionError on some data-dependent inputs (observed on a production
    scan cube, field-002 s44); the numpy path is slower but always correct."""
    import cupy as cp

    try:
        return cp.nanmedian(arr, axis=axis)
    except ZeroDivisionError:
        return cp.asarray(np.nanmedian(cp.asnumpy(arr), axis=axis))


def normalize_scan_cube_two_stage(snr_cube):
    """Position-wise random-path then velocity-field robust normalization."""
    preload_cuda_libraries()
    import cupy as cp

    medians = _nanmedian_robust(snr_cube, axis=0)
    deviations = cp.abs(snr_cube - medians[None, :])
    scatters = 1.4826 * _nanmedian_robust(deviations, axis=0)
    finite_scatters = scatters[cp.isfinite(scatters) & (scatters > 0.0)]
    scatter_floor = 0.5 * _nanmedian_robust(finite_scatters) if finite_scatters.size else 1e-12
    scatters = cp.maximum(scatters, scatter_floor)
    corrected = (snr_cube - medians[None, :]) / scatters[None, :]
    corrected[~cp.isfinite(corrected)] = cp.nan
    velocity_medians = _nanmedian_robust(corrected, axis=1)
    velocity_deviations = cp.abs(corrected - velocity_medians[:, None])
    velocity_scatters = 1.4826 * _nanmedian_robust(velocity_deviations, axis=1)
    finite_velocity_scatters = velocity_scatters[cp.isfinite(velocity_scatters) & (velocity_scatters > 0.0)]
    velocity_floor = 0.5 * _nanmedian_robust(finite_velocity_scatters) if finite_velocity_scatters.size else 1e-12
    velocity_scatters = cp.maximum(velocity_scatters, velocity_floor)
    normalized = (corrected - velocity_medians[:, None]) / velocity_scatters[:, None]
    return normalized, corrected, medians, scatters, velocity_medians, velocity_scatters


def summarize_normalized_cube(normalized, shape, vxs, vys, margin=8, max_candidates=10):
    """Summarize a normalized velocity-position cube into scan candidates."""
    preload_cuda_libraries()
    import cupy as cp

    height, width = shape
    npix = width * height
    score = cp.where(cp.isfinite(normalized), normalized, -cp.inf)
    indices = cp.argmax(score, axis=1)
    values = normalized[cp.arange(normalized.shape[0]), indices].get()
    indices_host = indices.get()
    rows = []
    for index, pixel in enumerate(indices_host):
        pixel = int(pixel)
        rows.append({
            "z": float(values[index]) if np.isfinite(values[index]) else None,
            "x": int(pixel % width + margin),
            "y": int(pixel // width + margin),
            "vx": float(vxs[index]),
            "vy": float(vys[index]),
        })
    ordered = sorted(rows, key=blind_search.scan_sort_key, reverse=True)
    return {
        "trial_count": int(len(rows) * npix),
        "velocity_count": int(len(rows)),
        "position_count": int(npix),
        "top": ordered[:20],
        "clustered_candidates": blind_search.cluster_candidates(ordered, max_candidates=max_candidates),
    }


def scan_exact_matched_velocities_gpu(numerator, inverse_variance, weights, tau, vxs, vys,
                                      dx_offsets, dy_offsets, margin, chunk_size=128):
    """GPU version of scan_exact_matched_velocities using a float32 CuPy kernel."""
    preload_cuda_libraries()
    import cupy as cp

    numerator32 = cp.asarray(np.ascontiguousarray(numerator, dtype=np.float32))
    ivar32 = cp.asarray(np.ascontiguousarray(inverse_variance, dtype=np.float32))
    weights32 = cp.asarray(np.ascontiguousarray(weights, dtype=np.float32))
    tau32 = cp.asarray(np.ascontiguousarray(tau, dtype=np.float32))
    dx32 = cp.asarray(np.ascontiguousarray(dx_offsets, dtype=np.float32))
    dy32 = cp.asarray(np.ascontiguousarray(dy_offsets, dtype=np.float32))
    kernel = cp.RawKernel(_GPU_KERNEL, "scan_matched_exact")
    nt, ny, nx = numerator.shape
    width = nx - 2 * margin
    height = ny - 2 * margin
    npix = width * height
    total_weight = float(np.sum(weights))
    required = float(0.9 * total_weight)
    result = np.empty((len(vxs), 6), dtype=np.float64)
    threads = 128
    blocks_x = int(np.ceil(npix / threads))
    for start in range(0, len(vxs), int(chunk_size)):
        stop = min(start + int(chunk_size), len(vxs))
        nvc = stop - start
        vx32 = cp.asarray(np.ascontiguousarray(vxs[start:stop], dtype=np.float32))
        vy32 = cp.asarray(np.ascontiguousarray(vys[start:stop], dtype=np.float32))
        dx_chunk = cp.ascontiguousarray(dx32[:, start:stop])
        dy_chunk = cp.ascontiguousarray(dy32[:, start:stop])
        pix_out = cp.empty((nvc * npix, 4), dtype=cp.float32)
        kernel(
            (blocks_x, nvc), (threads,),
            (numerator32, ivar32, weights32, tau32, vx32, vy32, dx_chunk, dy_chunk,
             nt, ny, nx, nvc, margin, np.float32(required), np.float32(total_weight), pix_out),
        )
        arr = pix_out.reshape(nvc, npix, 4)
        snr = arr[:, :, 0]
        finite = cp.isfinite(snr)
        score = cp.where(finite, snr, -cp.inf)
        indices = cp.argmax(score, axis=1)
        rows = arr[cp.arange(nvc), indices].get()
        has = finite[cp.arange(nvc), indices].get()
        indices_host = indices.get()
        for j in range(nvc):
            pixel = int(indices_host[j])
            row = start + j
            if not bool(has[j]):
                result[row] = [np.nan, np.nan, np.nan, np.nan, np.nan, rows[j, 3]]
            else:
                result[row] = [
                    float(rows[j, 0]),
                    float(pixel % width + margin),
                    float(pixel // width + margin),
                    float(rows[j, 1]),
                    float(rows[j, 2]),
                    float(rows[j, 3]),
                ]
        cp.get_default_memory_pool().free_all_blocks()
    return result


def estimate_random_path_noise_scale(numerator, inverse_variance, weights, tau, vxs, vys, dx_offsets, dy_offsets, margin=8, grid_count=5, use_gpu=False):
    """Median random-velocity S/N scatter over a spatial grid.

    Independent-pixel theory gives unit-scatter S/N only when frame covariances
    are negligible.  This robust benchmark estimate inflates measurement noise
    for the temporal-subtraction covariance actually present in the cleaned data.
    """
    ny, nx = numerator.shape[1:]
    xs = np.linspace(margin + 4, nx - margin - 5, int(grid_count))
    ys = np.linspace(margin + 4, ny - margin - 5, int(grid_count))
    positions = np.array([(x, y) for y in ys for x in xs], dtype=float)
    if use_gpu:
        all_values = fixed_positions_exact_matched_values_gpu(
            numerator, inverse_variance, weights, tau, positions, vxs, vys, dx_offsets, dy_offsets,
        )[:, :, 0]
    else:
        all_values = np.array([
            fixed_position_exact_matched_values(
                numerator, inverse_variance, weights, tau,
                float(x), float(y), vxs, vys, dx_offsets, dy_offsets,
            )[:, 0]
            for x, y in positions
        ])
    rows = []
    for (x, y), values in zip(positions, all_values):
        finite = values[np.isfinite(values)]
        if len(finite) < 10:
            continue
        rows.append({
            "x": float(x),
            "y": float(y),
            "median_snr": float(np.median(finite)),
            "scatter_snr": float(pilot.mad(finite)),
            "max_snr": float(np.max(finite)),
        })
    scatters = np.array([row["scatter_snr"] for row in rows if np.isfinite(row["scatter_snr"]) and row["scatter_snr"] > 0.0])
    factor = float(np.median(scatters)) if len(scatters) else 1.0
    return {
        "noise_scale_factor": factor,
        "grid_count": int(grid_count),
        "positions": rows,
        "method": "median random-velocity matched-filter S/N scatter over a spatial grid; empirical temporal-covariance correction",
    }


def summarize_matched_scan(out, vxs, vys, domain, max_candidates=10, noise_scale_factor=1.0):
    rows = []
    for i, row in enumerate(out):
        rows.append({
            "z": float(row[0] / noise_scale_factor) if np.isfinite(row[0]) else None,
            "raw_matched_filter_snr": float(row[0]) if np.isfinite(row[0]) else None,
            "x": int(row[1]) if np.isfinite(row[1]) else None,
            "y": int(row[2]) if np.isfinite(row[2]) else None,
            "vx": float(vxs[i]),
            "vy": float(vys[i]),
            "weighted_mean": float(row[3]) if np.isfinite(row[3]) else None,
            "inverse_variance": float(row[4]) if np.isfinite(row[4]) else None,
            "coverage_fraction": float(row[5]) if np.isfinite(row[5]) else None,
        })
    domain_rows = [row for row, keep in zip(rows, domain) if keep]
    ordered = sorted(domain_rows, key=blind_search.scan_sort_key, reverse=True)
    return {
        "trial_count": int(len(rows)),
        "domain_trial_count": int(len(domain_rows)),
        "top": ordered[:20],
        "clustered_candidates": blind_search.cluster_candidates(domain_rows, max_candidates=max_candidates),
    }



@njit(cache=True)
def exact_path_frame_measurements(numerator, inverse_variance, tau, x, y, vx, vy, dx, dy):
    """Per-frame matched numerator/inverse-variance samples along one exact path."""
    nt, ny, nx = numerator.shape
    numerator_flat = numerator.ravel()
    inverse_variance_flat = inverse_variance.ravel()
    num = np.zeros(nt, dtype=np.float64)
    ivar = np.zeros(nt, dtype=np.float64)
    inbounds = np.zeros(nt, dtype=np.bool_)
    for i in range(nt):
        sx = x + vx * tau[i] + dx[i]
        sy = y + vy * tau[i] + dy[i]
        x0 = int(np.floor(sx))
        y0 = int(np.floor(sy))
        if x0 < 0 or y0 < 0 or x0 + 1 >= nx or y0 + 1 >= ny:
            continue
        inbounds[i] = True
        fx = sx - x0
        fy = sy - y0
        base00 = (i * ny + y0) * nx + x0
        base01 = base00 + 1
        base10 = base00 + nx
        base11 = base10 + 1
        w00 = (1.0 - fx) * (1.0 - fy)
        w01 = fx * (1.0 - fy)
        w10 = (1.0 - fx) * fy
        w11 = fx * fy
        num[i] = (w00 * numerator_flat[base00] + w01 * numerator_flat[base01] +
                  w10 * numerator_flat[base10] + w11 * numerator_flat[base11])
        ivar[i] = (w00 * inverse_variance_flat[base00] + w01 * inverse_variance_flat[base01] +
                   w10 * inverse_variance_flat[base10] + w11 * inverse_variance_flat[base11])
    return num, ivar, inbounds


def calibrate_path_measurement(row, noise_scale_factor=1.0):
    factor = float(noise_scale_factor)
    if factor <= 0.0 or not np.isfinite(factor):
        factor = 1.0
    out = dict(row)
    if np.isfinite(out.get("sigma", np.nan)):
        out["sigma"] = float(out["sigma"] * factor)
        out["score"] = float(out["flux"] / out["sigma"]) if out["sigma"] > 0.0 else np.nan
        out["inverse_variance"] = float(out["inverse_variance"] / factor**2)
    return out


def combine_path_measurements(num, ivar, use):
    num_sum = float(np.sum(num[use]))
    iv_sum = float(np.sum(ivar[use]))
    if iv_sum <= 0.0:
        return {"flux": np.nan, "sigma": np.nan, "score": np.nan, "inverse_variance": 0.0, "frames": int(np.count_nonzero(use))}
    return {
        "flux": num_sum / iv_sum,
        "sigma": 1.0 / np.sqrt(iv_sum),
        "score": num_sum / np.sqrt(iv_sum),
        "inverse_variance": iv_sum,
        "frames": int(np.count_nonzero(use)),
    }


def nearest_velocity_index(candidate, vxs, vys):
    return int(np.argmin((vxs - float(candidate["vx"]))**2 + (vys - float(candidate["vy"]))**2))


def matched_fixed_path_measurements(candidate, numerator, inverse_variance, tau, vxs, vys, dx_offsets, dy_offsets):
    index = nearest_velocity_index(candidate, vxs, vys)
    return exact_path_frame_measurements(
        numerator, inverse_variance, tau,
        float(candidate["x"]), float(candidate["y"]),
        float(candidate["vx"]), float(candidate["vy"]),
        dx_offsets[:, index], dy_offsets[:, index],
    )


def matched_fixed_trial_scores(candidate, numerator, inverse_variance, weights, tau, vxs, vys, dx_offsets, dy_offsets, noise_scale_factor=1.0):
    num, ivar, inbounds = matched_fixed_path_measurements(
        candidate, numerator, inverse_variance, tau, vxs, vys, dx_offsets, dy_offsets
    )
    use = inbounds & (ivar > 0.0)
    full = combine_path_measurements(num, ivar, use)
    half_scores = []
    for label, half in (("first", tau <= 0.0), ("second", tau > 0.0)):
        half_scores.append({"split": label, **calibrate_path_measurement(combine_path_measurements(num, ivar, use & half), noise_scale_factor)})
    index = nearest_velocity_index(candidate, vxs, vys)
    reversed_tau = np.ascontiguousarray(-tau[::-1])
    reversed_num, reversed_ivar, reversed_inbounds = exact_path_frame_measurements(
        np.ascontiguousarray(numerator[::-1]), np.ascontiguousarray(inverse_variance[::-1]), reversed_tau,
        float(candidate["x"]), float(candidate["y"]), float(candidate["vx"]), float(candidate["vy"]),
        np.ascontiguousarray(-dx_offsets[::-1, index]), np.ascontiguousarray(-dy_offsets[::-1, index]),
    )
    reversed_use = reversed_inbounds & (reversed_ivar > 0.0)
    reversed_full = calibrate_path_measurement(
        combine_path_measurements(reversed_num, reversed_ivar, reversed_use), noise_scale_factor
    )
    stationary_num, stationary_ivar, stationary_inbounds = exact_path_frame_measurements(
        numerator, inverse_variance, tau,
        float(candidate["x"]), float(candidate["y"]), 0.0, 0.0,
        np.zeros_like(tau), np.zeros_like(tau),
    )
    stationary = calibrate_path_measurement(
        combine_path_measurements(stationary_num, stationary_ivar, stationary_inbounds & (stationary_ivar > 0.0)),
        noise_scale_factor,
    )
    return {
        "raw_matched_filter_snr": full["score"],
        "calibrated_matched_filter_snr": full["score"] / float(noise_scale_factor),
        "mean_amplitude": full["flux"],
        "amplitude_sigma": full["sigma"] * float(noise_scale_factor),
        "coverage_fraction": float(np.sum(weights[use]) / np.sum(weights)),
        "splits": half_scores,
        "reversed_time_raw_snr": reversed_full["score"],
        "stationary_raw_snr": stationary["score"],
        "noise_scale_factor": float(noise_scale_factor),
        "segments": matched_segmented_scores(num, ivar, use, tau, noise_scale_factor=noise_scale_factor),
    }


def matched_segmented_scores(num, ivar, valid, tau, count=6, noise_scale_factor=1.0):
    masks = blind_search.segment_masks(tau, count=count)
    rows = []
    for index, mask in enumerate(masks):
        rows.append(dict(segment=index, **calibrate_path_measurement(
            combine_path_measurements(num, ivar, valid & mask), noise_scale_factor
        )))
    measured = [
        row for row in rows
        if np.isfinite(row["flux"]) and np.isfinite(row["sigma"]) and row["sigma"] > 0.0
    ]
    if len(measured) >= 2:
        inverse_variance = np.array([1.0 / row["sigma"]**2 for row in measured])
        flux = np.array([row["flux"] for row in measured])
        mean = float(np.sum(flux * inverse_variance) / np.sum(inverse_variance))
        sigma = np.array([row["sigma"] for row in measured])
        effective_sigma = np.sqrt(sigma**2 + (0.30 * np.abs(flux))**2)
        chi2_dof = float(np.sum(((flux - mean) / effective_sigma)**2) / max(len(measured) - 1, 1))
    else:
        chi2_dof = None
    full = calibrate_path_measurement(combine_path_measurements(num, ivar, valid), noise_scale_factor)
    if measured:
        strongest_row = max(measured, key=lambda row: row["flux"])
        strongest_mask = masks[int(strongest_row["segment"])]
        without = calibrate_path_measurement(combine_path_measurements(num, ivar, valid & ~strongest_mask), noise_scale_factor)
        strongest = int(strongest_row["segment"])
    else:
        without = {"score": np.nan}
        strongest = None
    full_score = full["score"]
    without_score = without["score"]
    return {
        "count": int(len(rows)),
        "measured_count": int(len(measured)),
        "flux_chi2_per_dof": chi2_dof,
        "scatter_allowance_fraction": 0.30,
        "strongest_segment": strongest,
        "without_strongest_score": float(without_score) if np.isfinite(without_score) else None,
        "without_strongest_fraction_of_full": float(without_score / full_score) if full_score and np.isfinite(without_score) else None,
        "rows": blind_search.json_ready(rows),
        "noise_model": "inverse-variance Gaussian matched-filter segment amplitudes; temporal covariance not included",
    }

def paper_consistency_verdict(calibration, min_calibrated_snr=7.0, max_flux_chi2_per_dof=2.5, min_without_strongest_fraction=0.6):
    """Apply the Han-style single-sector matched-filter consistency cuts."""
    fixed = calibration.get("fixed_trial", {})
    segments = fixed.get("segments", {})
    z = fixed.get("calibrated_matched_filter_snr")
    chi2 = segments.get("flux_chi2_per_dof")
    fraction = segments.get("without_strongest_fraction_of_full")
    measured = segments.get("measured_count", 0)
    checks = {
        "calibrated_snr": z is not None and np.isfinite(z) and float(z) >= float(min_calibrated_snr),
        "measured_segments": int(measured or 0) >= 4,
        "flux_chi2_per_dof": chi2 is not None and np.isfinite(chi2) and float(chi2) < float(max_flux_chi2_per_dof),
        "without_strongest_fraction": fraction is not None and np.isfinite(fraction) and float(fraction) >= float(min_without_strongest_fraction),
    }
    return {
        "passed": bool(all(checks.values())),
        "checks": checks,
        "criteria": {
            "min_calibrated_snr": float(min_calibrated_snr),
            "max_flux_chi2_per_dof": float(max_flux_chi2_per_dof),
            "min_without_strongest_fraction_of_full": float(min_without_strongest_fraction),
            "min_measured_segments": 4,
        },
    }


def annotate_consistency(calibrations, max_flux_chi2_per_dof=2.5):
    for row in calibrations:
        row["paper_consistency"] = paper_consistency_verdict(row, max_flux_chi2_per_dof=max_flux_chi2_per_dof)
    return calibrations


def matched_random_path_calibration(candidate, numerator, inverse_variance, weights, tau, vxs, vys, dx_offsets, dy_offsets, noise_scale_factor=1.0, use_gpu=False):
    velocity_distance = (vxs - float(candidate["vx"]))**2 + (vys - float(candidate["vy"]))**2
    index = int(np.argmin(velocity_distance))
    if use_gpu:
        values = fixed_positions_exact_matched_values_gpu(
            numerator, inverse_variance, weights, tau,
            np.array([[float(candidate["x"]), float(candidate["y"])]]),
            vxs, vys, dx_offsets, dy_offsets,
        )[0]
    else:
        values = fixed_position_exact_matched_values(
            numerator, inverse_variance, weights, tau,
            float(candidate["x"]), float(candidate["y"]),
            vxs, vys, dx_offsets, dy_offsets,
        )
    snr_values = values[:, 0]
    finite = snr_values[np.isfinite(snr_values)]
    target = float(snr_values[index]) if np.isfinite(snr_values[index]) else np.nan
    if len(finite) >= 10:
        random_median = float(np.median(finite))
        random_scatter = float(pilot.mad(finite))
        random_score = (target - random_median) / random_scatter if random_scatter > 0 else np.nan
    else:
        random_median = np.nan
        random_scatter = np.nan
        random_score = np.nan
    dx = dx_offsets[:, index]
    dy = dy_offsets[:, index]
    snr_map, _, _ = single_trial_matched_map(
        numerator, inverse_variance, weights, tau,
        float(candidate["vx"]), float(candidate["vy"]), dx, dy, margin=8,
    )
    x = int(round(candidate["x"]))
    y = int(round(candidate["y"]))
    yy, xx = np.indices(snr_map.shape)
    radius2 = (xx - x)**2 + (yy - y)**2
    local_mask = (radius2 <= 50.0**2) & (radius2 > 6.0**2) & np.isfinite(snr_map)
    local_values = snr_map[local_mask]
    if len(local_values) < 100 or not np.isfinite(snr_map[y, x]):
        local_score = np.nan
        local_median = np.nan
        local_scatter = np.nan
    else:
        local_median = float(np.median(local_values))
        local_scatter = float(pilot.mad(local_values))
        local_score = (float(snr_map[y, x]) - local_median) / local_scatter if local_scatter > 0 else np.nan
    return {
        "raw_matched_filter_snr": target,
        "random_path_score": float(random_score) if np.isfinite(random_score) else None,
        "same_path_local_score": float(local_score) if np.isfinite(local_score) else None,
        "random_path_median_snr": random_median,
        "random_path_scatter_snr": random_scatter,
        "same_path_local_median_snr": float(local_median) if np.isfinite(local_median) else None,
        "same_path_local_scatter_snr": float(local_scatter) if np.isfinite(local_scatter) else None,
        "coverage_fraction": float(values[index, 2]),
        "velocity_grid_index": index,
        "fixed_trial": blind_search.json_ready(matched_fixed_trial_scores(
            candidate, numerator, inverse_variance, weights, tau, vxs, vys, dx_offsets, dy_offsets,
            noise_scale_factor=noise_scale_factor,
        )),
        "model": "Gaussian matched-filter inverse-variance statistic; random-path and local calibration empirically account for correlated residuals, but remain benchmark-scale rather than a formal all-sky trials factor",
    }


def two_stage_matched_local_calibration(candidate, numerator, inverse_variance, weights, tau, vxs, vys, dx_offsets, dy_offsets, radius=50.0, exclusion_radius=6.0, margin=8):
    """GPU random-path then local-position matched-filter calibration.

    First each position's velocity distribution is robustly normalized. Then
    the candidate velocity's corrected value is compared with the distribution
    of corrected values at nearby independent positions. Both the same-velocity
    and velocity-maximized local variants are returned because the Han et al.
    text does not specify the exact second-stage reduction.
    """
    height, width = numerator.shape[1:]
    xc = float(candidate["x"])
    yc = float(candidate["y"])
    velocity_distance = (vxs - float(candidate["vx"]))**2 + (vys - float(candidate["vy"]))**2
    velocity_index = int(np.argmin(velocity_distance))
    positions = []
    for y in range(int(margin), int(height - margin)):
        for x in range(int(margin), int(width - margin)):
            if (x - xc)**2 + (y - yc)**2 <= float(radius)**2:
                positions.append((x, y))
    if len(positions) < 20:
        return {"two_stage_random_score": None, "two_stage_local_score": None}
    values = fixed_positions_exact_matched_values_gpu(
        numerator, inverse_variance, weights, tau, positions, vxs, vys, dx_offsets, dy_offsets
    )[:, :, 0]
    medians = np.nanmedian(values, axis=1)
    scatters = np.array([pilot.mad(row[np.isfinite(row)]) for row in values], dtype=float)
    usable = np.isfinite(scatters) & (scatters > 0.0)
    corrected = np.full_like(values, np.nan, dtype=float)
    corrected[usable] = (values[usable] - medians[usable, None]) / scatters[usable, None]
    center_distances = np.array([np.hypot(x - xc, y - yc) for x, y in positions])
    center_index = int(np.argmin(center_distances))
    target_corrected = float(corrected[center_index, velocity_index])
    same_velocity = corrected[:, velocity_index]
    local_mask = (center_distances > float(exclusion_radius)) & np.isfinite(same_velocity)
    result = {
        "position_count": int(len(positions)),
        "usable_position_count": int(np.count_nonzero(usable)),
        "two_stage_random_score": target_corrected,
        "random_path_position_scatter": float(scatters[center_index]),
        "random_path_position_median": float(medians[center_index]),
    }
    if np.count_nonzero(local_mask) >= 20:
        local_values = same_velocity[local_mask]
        local_median = float(np.median(local_values))
        local_scatter = float(pilot.mad(local_values))
        result.update({
            "two_stage_local_score": float((target_corrected - local_median) / local_scatter) if local_scatter > 0 else None,
            "two_stage_local_median": local_median,
            "two_stage_local_scatter": local_scatter,
            "two_stage_local_position_count": int(np.count_nonzero(local_mask)),
        })
    else:
        result.update({"two_stage_local_score": None})
    max_corrected = np.nanmax(corrected, axis=1)
    max_mask = (center_distances > float(exclusion_radius)) & np.isfinite(max_corrected)
    if np.count_nonzero(max_mask) >= 20:
        local_values = max_corrected[max_mask]
        local_median = float(np.median(local_values))
        local_scatter = float(pilot.mad(local_values))
        target_max = float(max_corrected[center_index])
        result.update({
            "two_stage_velocity_max_score": float((target_max - local_median) / local_scatter) if local_scatter > 0 else None,
            "two_stage_velocity_max_at_candidate": target_max,
            "two_stage_velocity_max_local_median": local_median,
            "two_stage_velocity_max_local_scatter": local_scatter,
        })
    return result


def run_exact_scan(numerator, inverse_variance, weights, tau, vxs, vys, dx_offsets, dy_offsets, args):
    if args.cpu:
        return scan_exact_matched_velocities(
            numerator, inverse_variance, weights, tau, vxs, vys, dx_offsets, dy_offsets, args.margin
        )
    return scan_exact_matched_velocities_gpu(
        numerator, inverse_variance, weights, tau, vxs, vys, dx_offsets, dy_offsets, args.margin,
        chunk_size=args.gpu_chunk_size,
    )


def scan_file(args):
    source, wcs, meta, residuals, coefficients = load_residuals(
        args.fits, args.gaia_cache, args.residual_cache, bin_hours=args.bin_hours,
        epsf_solver=args.epsf_solver,
    )
    use_bins, rejection_meta = quality_bins(
        residuals, coefficients, background_sigma=args.background_outlier_sigma
    )
    tm = source.time[use_bins]
    numerator, inverse_variance, weights, noise_scale, filter_meta = prepare_matched_filter_frames(
        residuals[use_bins], tm, filter_sigma=args.filter_sigma
    )
    reference_epoch = float(np.median(source.time))
    tau = tm - reference_epoch
    reference_jd = reference_epoch + 2457000.0
    half_span = float(np.max(np.abs(tau)) + 1.0)
    ephemeris = TessEphemeris.load(
        reference_jd - half_span, reference_jd + half_span,
        cache_dir=args.ephemeris_cache, step_hours=args.ephemeris_step_hours,
        cache_only=args.ephemeris_cache_only,
    )
    geometry = blind_search.parallax_geometry(
        wcs, reference_epoch, numerator.shape[1:], observer_position_at=ephemeris.position_equatorial,
        fit_offsets=tau, fit_weights=weights,
    )
    scale = blind_search.pixel_scale_deg(wcs, numerator.shape[1:])
    if args.oriented_velocity_grid:
        vxs_all, vys_all = blind_search.oriented_velocity_grid(
            geometry["parallax_direction_px_day"], args.min_speed, args.max_speed,
            args.parallactic_cone_deg, args.velocity_step,
        )
    else:
        vxs_all, vys_all = blind_search.velocity_grid(
            -6.0, 0.0, args.velocity_step, -3.2, 3.2, args.velocity_step,
        )
    domain_all = blind_search.cone_domain(
        vxs_all, vys_all, geometry["parallax_direction_px_day"],
        min_speed=args.min_speed, max_speed=args.max_speed,
        max_angle_deg=args.parallactic_cone_deg,
    )
    indices = np.flatnonzero(domain_all)
    vxs = np.ascontiguousarray(vxs_all[indices])
    vys = np.ascontiguousarray(vys_all[indices])
    speeds = np.hypot(vxs, vys)
    distances = np.array([blind_search.circular_distance_from_speed(speed, scale) for speed in speeds])
    observer_path = blind_search.SectorObserverPath(
        wcs, reference_epoch, numerator.shape[1:], tau, weights,
        observer_position_at=ephemeris.position_equatorial,
    )
    dx_offsets, dy_offsets = observer_path.trial_offsets(tau, distances)
    noise_calibration = estimate_random_path_noise_scale(
        numerator, inverse_variance, weights, tau, vxs, vys, dx_offsets, dy_offsets,
        margin=args.margin, grid_count=args.noise_grid_count, use_gpu=not args.cpu,
    )
    noise_scale_factor = float(noise_calibration["noise_scale_factor"])
    domain = np.ones(len(vxs), dtype=bool)
    started = time.time()
    scan = run_exact_scan(numerator, inverse_variance, weights, tau, vxs, vys, dx_offsets, dy_offsets, args)
    scan_seconds = time.time() - started
    summary = summarize_matched_scan(scan, vxs, vys, domain, noise_scale_factor=noise_scale_factor)
    summary["scan_seconds"] = float(scan_seconds)
    time_controls = None
    if not args.no_time_controls:
        reversed_numerator = np.ascontiguousarray(numerator[::-1])
        reversed_inverse_variance = np.ascontiguousarray(inverse_variance[::-1])
        reversed_weights = np.ascontiguousarray(weights[::-1])
        reversed_tau = np.ascontiguousarray(-tau[::-1])
        reversed_dx = np.ascontiguousarray(-dx_offsets[::-1, :])
        reversed_dy = np.ascontiguousarray(-dy_offsets[::-1, :])
        started_control = time.time()
        reversed_scan = run_exact_scan(
            reversed_numerator, reversed_inverse_variance, reversed_weights, reversed_tau,
            vxs, vys, reversed_dx, reversed_dy, args,
        )
        reversed_seconds = time.time() - started_control
        rng = np.random.default_rng(args.seed)
        permutation = rng.permutation(len(tau))
        scrambled_tau = np.ascontiguousarray(tau[permutation])
        scrambled_dx = np.ascontiguousarray(dx_offsets[permutation, :])
        scrambled_dy = np.ascontiguousarray(dy_offsets[permutation, :])
        started_control = time.time()
        permuted_scan = run_exact_scan(
            numerator, inverse_variance, weights, scrambled_tau,
            vxs, vys, scrambled_dx, scrambled_dy, args,
        )
        permuted_seconds = time.time() - started_control
        time_controls = {
            "reversed_time": summarize_matched_scan(reversed_scan, vxs, vys, domain, noise_scale_factor=noise_scale_factor),
            "permuted_time": summarize_matched_scan(permuted_scan, vxs, vys, domain, noise_scale_factor=noise_scale_factor),
            "reversed_scan_seconds": float(reversed_seconds),
            "permuted_scan_seconds": float(permuted_seconds),
            "note": "Time controls are diagnostics for empirical false-alarm calibration, not a formal all-sky trials factor.",
        }
        time_controls["reversed_time"]["scan_seconds"] = float(reversed_seconds)
        time_controls["permuted_time"]["scan_seconds"] = float(permuted_seconds)
    normalized_scan = None
    if not args.cpu:
        started_normalized = time.time()
        snr_cube = scan_exact_matched_cube_gpu(
            numerator, inverse_variance, weights, tau, vxs, vys, dx_offsets, dy_offsets, args.margin,
            chunk_size=args.gpu_chunk_size,
        )
        normalized, corrected, position_medians, position_scatters, velocity_medians, velocity_scatters = normalize_scan_cube_two_stage(snr_cube)
        interior_shape = (numerator.shape[1] - 2 * args.margin, numerator.shape[2] - 2 * args.margin)
        normalized_scan = summarize_normalized_cube(
            normalized, interior_shape, vxs, vys, margin=args.margin
        )
        normalized_scan["normalization_seconds"] = float(time.time() - started_normalized)
        normalized_scan["model"] = (
            "position-wise random-velocity MAD normalization followed by velocity-field MAD normalization; "
            "position random-path scatter floored at half the field median to suppress low-coverage edge artifacts"
        )
    calibrations = annotate_consistency([
        dict(rank=row["rank"], x=row["x"], y=row["y"], vx=row["vx"], vy=row["vy"],
             **matched_random_path_calibration(
                 row, numerator, inverse_variance, weights, tau, vxs, vys, dx_offsets, dy_offsets,
                 noise_scale_factor=noise_scale_factor, use_gpu=not args.cpu,
             ))
        for row in summary["clustered_candidates"][:args.calibrate_candidates]
    ], max_flux_chi2_per_dof=args.max_flux_chi2_per_dof)
    consistent_candidates = [row for row in calibrations if row["paper_consistency"]["passed"]]
    result = blind_search.json_ready({
        "schema": "tno2-matched-filter-scan-v2-truthfree",
        "mode": "blind curve-aware Gaussian matched-filter scan; benchmark truth scoring is a separate post-selection artifact",
        "coverage_model": "a frame counts toward track coverage only when its bilinearly interpolated inverse variance is positive",
        "path_model": "exact tabulated TESS-spacecraft parallax path residuals scaled in inverse distance, plus trial-linear motion",
        "matched_filter": filter_meta,
        "noise_calibration": noise_calibration,
        "scan_backend": "cpu-numba" if args.cpu else "gpu-cupy-float32",
        "search_domain": {
            "speed_range_px_day": [args.min_speed, args.max_speed],
            "parallactic_cone_deg": args.parallactic_cone_deg,
            "velocity_step_px_day": args.velocity_step,
            "velocity_plane": "oriented-parallax" if args.oriented_velocity_grid else "legacy-westward",
            "raw_grid_count": int(len(vxs_all)),
            "domain_trial_count": int(len(vxs)),
        },
        "input_bins": int(len(source.time)),
        "retained_bins": int(len(tm)),
        "calibrate_candidates": int(args.calibrate_candidates),
        "reference_epoch_btjd": reference_epoch,
        "ephemeris_step_hours": float(args.ephemeris_step_hours),
        "margin_px": float(args.margin),
        "time_offset_range_days": [float(np.min(tau)), float(np.max(tau))],
        "exact_observer_path": observer_path.summary,
        "curvature_model": geometry,
        "pixel_scale_deg": scale,
        **rejection_meta,
        **meta,
        "forward_time": summary,
        **({"time_controls": time_controls} if time_controls is not None else {}),
        "post_selection_candidate_matched_calibrations": calibrations,
        **({"two_stage_normalized_scan": normalized_scan} if normalized_scan is not None else {}),
        "post_selection_consistency_filtered_candidates": [
            {key: row[key] for key in ("rank", "x", "y", "vx", "vy", "random_path_score", "same_path_local_score")}
            | {"calibrated_matched_filter_snr": row["fixed_trial"]["calibrated_matched_filter_snr"]}
            for row in consistent_candidates
        ],
        "post_selection_consistency_filtered_count": int(len(consistent_candidates)),
    })
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / args.metrics_name).write_text(
        json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "scan_seconds": scan_seconds,
        "top": summary["top"][0],
        "consistency_filtered_count": len(consistent_candidates),
    }, separators=(",", ":"), allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("fits", type=Path)
    parser.add_argument("--gaia-cache", type=Path, default=Path("gaia-dr3-cache.ecsv"))
    parser.add_argument("--residual-cache", type=Path, default=Path("gaia-residual-cache.npz"))
    parser.add_argument("--ephemeris-cache", type=Path, default=Path("tess-ephemeris-cache"))
    parser.add_argument("--ephemeris-cache-only", action="store_true")
    parser.add_argument("--ephemeris-step-hours", type=float, default=3.0)
    parser.add_argument("--out", type=Path, default=Path("."))
    parser.add_argument("--metrics-name", default="matched-filter-scan-metrics.json")
    parser.add_argument("--bin-hours", type=float, default=3.0)
    parser.add_argument("--epsf-solver", choices=sorted(EPSF_SOLVERS), default=EPSF_SOLVER_RANK_REVEALING)
    parser.add_argument("--background-outlier-sigma", type=float, default=TESS_INSTRUMENT.background_outlier_sigma)
    parser.add_argument("--filter-sigma", type=float, default=TESS_INSTRUMENT.filter_sigma_px)
    parser.add_argument("--velocity-step", type=float, default=0.04)
    parser.add_argument("--oriented-velocity-grid", action="store_true")
    parser.add_argument("--min-speed", type=float, default=1.0)
    parser.add_argument("--max-speed", type=float, default=6.0)
    parser.add_argument("--parallactic-cone-deg", type=float, default=30.0)
    parser.add_argument("--max-flux-chi2-per-dof", type=float, default=2.5, help="consistency gate threshold; production default 2.5, powered-pilot-v3 uses 4.0 per chain-retention-audit")
    parser.add_argument("--margin", type=int, default=8)
    parser.add_argument("--calibrate-candidates", type=int, default=10)
    parser.add_argument("--noise-grid-count", type=int, default=5)
    parser.add_argument("--gpu-chunk-size", type=int, default=128)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--no-time-controls", action="store_true")
    parser.add_argument("--seed", type=int, default=4)
    args = parser.parse_args()
    scan_file(args)


if __name__ == "__main__":
    main()
