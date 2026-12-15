"""Sub-grid velocity refinement for scan candidates.

Scan candidates are quantized to the velocity grid node of their peak. For
followup fan sizing the velocity error tail drives cost, so refinement matters.
Two-part refinement per candidate: rescan a small fine velocity cube around
the grid peak, then parabola-fit the S/N maximum in (vx, vy).
"""
import numpy as np

from blind_search import prepare_search_frames, scan_velocities


def fine_scan(residuals, tm, vx0, vy0, margin, reference_epoch, step=0.008, radius=0.032):
    """Rescan velocities within +/-radius of (vx0, vy0) at fine step."""
    data, weights, _ = prepare_search_frames(residuals, tm)
    tau = tm - reference_epoch
    offs = np.arange(-radius, radius + 0.5 * step, step)
    vxs = (vx0 + offs).astype(np.float64)
    rows_best = None
    # scan each vx row with the matching vy offsets collapsed is not separable;
    # scan the full small (vx, vy) cube
    vyv = (vy0 + offs).astype(np.float64)
    gx, gy = np.meshgrid(vxs, vyv, indexing="ij")
    vx_flat = gx.ravel()
    vy_flat = gy.ravel()
    out = scan_velocities(data, weights, tau, vx_flat, vy_flat, margin)
    # pick the velocity whose candidate best matches position? caller matches.
    return vx_flat, vy_flat, out


def parabolic_vertex(values):
    """Parabolic vertex offset for samples at -1,0,+1 given (zm,z0,zp)."""
    zm, z0, zp = values
    denom = zm - 2.0 * z0 + zp
    if denom >= 0 or abs(denom) < 1e-12:
        return 0.0
    return float(np.clip(0.5 * (zm - zp) / denom, -1.0, 1.0))


def refine_velocity_cube(vx_flat, vy_flat, out, step):
    """Find the peak in the fine cube and parabola-refine in both axes."""
    z = out[:, 0]
    i0 = int(np.argmax(z))
    vx0, vy0 = float(vx_flat[i0]), float(vy_flat[i0])
    # build the 2d z-map indexed by (vx, vy) grid
    ux = sorted(set(np.round(vx_flat, 9)))
    uy = sorted(set(np.round(vy_flat, 9)))
    xi = {v: i for i, v in enumerate(ux)}
    yi = {v: i for i, v in enumerate(uy)}
    zmap = np.full((len(ux), len(uy)), -np.inf)
    for i in range(len(z)):
        zmap[xi[round(float(vx_flat[i]), 9)], yi[round(float(vy_flat[i]), 9)]] = z[i]
    ix, iy = xi[round(vx0, 9)], yi[round(vy0, 9)]
    dx = 0.0
    dy = 0.0
    if 0 < ix < len(ux) - 1:
        dx = parabolic_vertex((zmap[ix - 1, iy], zmap[ix, iy], zmap[ix + 1, iy]))
    if 0 < iy < len(uy) - 1:
        dy = parabolic_vertex((zmap[ix, iy - 1], zmap[ix, iy], zmap[ix, iy + 1]))
    return {
        "vx": vx0 + dx * step,
        "vy": vy0 + dy * step,
        "z": float(z[i0]),
        "x": int(out[i0, 1]),
        "y": int(out[i0, 2]),
    }
