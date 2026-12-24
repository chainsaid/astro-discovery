"""Cross-night tracklet linker for the hierarchical DECam scan architecture.

Per-night scans produce tracklets: sky position at the night's median epoch,
plus a velocity measured within the night (poorly constrained over ~hours).
Distant movers allow a much simpler link than main-belt objects: over days,
their sky motion is dominated by the same linear rate, so tracklets from
different nights must lie on a single great-circle-ish linear path.

Link test (linear, tangent plane): given tracklets (ra_i, dec_i, t_i) from
nights i,j,..., fit linear rates; chi2 of the fit gates the link. The scan's
within-night velocity (when significant) is a bonus consistency check, not a
requirement — single-night velocity leverage is weak by design.
"""
import numpy as np


def fit_linear_track(times, ras, decs, ra0=None, dec0=None):
    """Fit ra(t) = ra0 + vra*(t-t0), dec likewise. Returns chi2, vra, vdec, positions at mean epoch."""
    t = np.asarray(times) - np.mean(times)
    A = np.vstack([np.ones_like(t), t]).T
    cra, *_ = np.linalg.lstsq(A, ras, rcond=None)
    cdec, *_ = np.linalg.lstsq(A, decs, rcond=None)
    res_ra = ras - A @ cra
    res_dec = decs - A @ cdec
    cosd = np.cos(np.deg2rad(np.mean(decs)))
    chi2 = float(np.sum((res_ra * cosd) ** 2 + res_dec ** 2) / max(len(t) - 2, 1))
    return {
        "chi2_per_dof": chi2,
        "vra": float(cra[1]), "vdec": float(cdec[1]),
        "ra_mid": float(cra[0]), "dec_mid": float(cdec[0]),
        "resid_mas": float(np.sqrt(np.max((res_ra * cosd) ** 2 + res_dec ** 2)) * 3.6e6),
    }


def link_tracklets(tracklets, max_chi2=1e-4):
    """tracklets: list of dicts with epoch_jd, ra, dec, night, plus scan metadata.
    Brute-force pair compatibility first: for each pair of nights, fit and gate.
    Returns list of linked chains."""
    chains = []
    used = set()
    for i, ti in enumerate(tracklets):
        if i in used:
            continue
        chain = [ti]
        used.add(i)
        for j, tj in enumerate(tracklets):
            if j in used:
                continue
            # Same-night pairs are not independent observations: nearby hits
            # in one night trivially fit a line and must never count as a
            # cross-night link.
            if tj.get("night") in {c.get("night") for c in chain}:
                continue
            cand = chain + [tj]
            fit = fit_linear_track(
                [c["epoch_jd"] for c in cand],
                [c["ra"] for c in cand],
                [c["dec"] for c in cand],
            )
            if fit["chi2_per_dof"] < max_chi2:
                chain.append(tj)
                used.add(j)
        if len(chain) >= 2:
            fit = fit_linear_track(
                [c["epoch_jd"] for c in chain],
                [c["ra"] for c in chain],
                [c["dec"] for c in chain],
            )
            chains.append({"tracklets": chain, "fit": fit, "n_nights": len(chain)})
    return chains
