"""Cross-night tracklet linking for DECam dense-night series.

A tracklet is one night's scan detection: reference-time position + scan
velocity, where intra-night velocity is degenerate (~50-70 px/day sigma on a
1-hour baseline) but position is pinned to ~1 px. Linking tests whether a
pair of tracklets from different nights can be the same linearly-moving
object: there must exist a single velocity putting the night-A position on
the night-B position within tolerance, and that velocity must be consistent
with BOTH nights' scan velocity posteriors (loose intra-night but nonzero
constraint) and with the physical velocity envelope.

First-order linear approximation: over 1-2 day baselines at TNO distances
parallax curvature is sub-pixel to few-pixel; the consistency chi2 absorbs
it into the tolerance. Refinement (distance-parameterized parallax scan)
belongs to the production driver, exactly as in the TESS hierarchy.
"""
import numpy as np


def extract_tracklets(scan_rows, vxs, vys, snr_threshold=7.0, dedupe_px=10):
    """Distinct scan detections above threshold, best row per dedupe cell."""
    order = np.argsort(-scan_rows[:, 0])
    seen = set()
    out = []
    for oi in order:
        r = scan_rows[oi]
        if not np.isfinite(r[0]) or r[0] < snr_threshold:
            continue
        key = (int(r[4]) // dedupe_px, int(r[5]) // dedupe_px)
        if key in seen:
            continue
        seen.add(key)
        out.append({
            "snr": float(r[0]), "x": float(r[4]), "y": float(r[5]),
            "vx": float(vxs[oi]), "vy": float(vys[oi]),
        })
    return out


def link_pairs(tracklets_a, tracklets_b, dt_days, max_pos_err=3.0, vmax=1500.0):
    """Test every a/b tracklet pair for linear-motion consistency.

    dt_days: time difference between the two nights' reference times.
    Returns list of linked candidates with implied velocity and residuals.
    """
    linked = []
    for ta in tracklets_a:
        for tb in tracklets_b:
            vx = (tb["x"] - ta["x"]) / dt_days
            vy = (tb["y"] - ta["y"]) / dt_days
            v = np.hypot(vx, vy)
            if v > vmax:
                continue
            # scan-posterior consistency: implied velocity should lie within
            # each night's degenerate scan band — loose cut, intra-night sigma
            # ~60-80 px/day dominated by the short-baseline degeneracy
            dvx_a = abs(vx - ta["vx"]); dvy_a = abs(vy - ta["vy"])
            dvx_b = abs(vx - tb["vx"]); dvy_b = abs(vy - tb["vy"])
            if max(dvx_a, dvy_a) > 120 or max(dvx_b, dvy_b) > 120:
                continue
            linked.append({
                "a": ta, "b": tb, "vx": float(vx), "vy": float(vy),
                "speed": float(v),
                "scan_dev": float(max(dvx_a, dvy_a, dvx_b, dvy_b)),
            })
    return linked
