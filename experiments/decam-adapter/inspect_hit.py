"""Visual inspection of a scan hit — the mandatory final triage gate (lesson 28).

Renders per-frame patches of the raw cube around the hit's reference position
(propagated by the hit velocity to each frame) so a human or vision-capable
reviewer can classify: point source moving smoothly = candidate; fuzzy blob
fixed across frames / dipole = artifact.

Usage: python inspect_hit.py <series_dir> <x> <y> <vx> <vy> [--out png]
"""
import sys
from pathlib import Path

import numpy as np


def render(series_dir, x, y, vx, vy, out_path, half=14, vmax=30):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import json
    from astropy.time import Time
    series_dir = Path(series_dir)
    idxp = series_dir / "series-index.json"
    if idxp.exists():
        # index defines the scanned frame set; raw sidecars may include
        # exposures the scan excluded — cropping those misses the source
        metas = json.loads(idxp.read_text())
    else:
        metas = [json.loads(p.read_text()) for p in sorted(series_dir.glob("cutout-*.json"))]
    # The cube builder keeps a single filter; mixed-filter sidecars would
    # mis-time the propagation. Match the dominant filter.
    if metas:
        from collections import Counter
        dominant = Counter(str(m.get("filter", ""))[0] for m in metas).most_common(1)[0][0]
        metas = [m for m in metas if str(m.get("filter", ""))[0] == dominant]
    jds = None
    if metas:
        jds = [Time(m["date_obs"].replace(" ", "T")[:19], format="isot").jd for m in metas]
    z = np.load(Path(series_dir) / "residual-cube.npz")
    cube = z["cube"]
    # per-frame position: scan positions are at reference epoch (mid-time);
    # approximate per-frame offset using frame index relative to mid-frame.
    n = cube.shape[0]
    mid = (n - 1) / 2.0
    cols = 7
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
    axes = np.atleast_2d(axes)
    for fi in range(n):
        ax = axes[fi // cols, fi % cols]
        # frames span ~1.5h typically; use frame-index fraction of the night
        # as a proxy for time in days scaled by the total span. Caller passes
        # vx/vy in px/day; positions propagate by fractional night span.
        if jds and fi < len(jds):
            dt_days = jds[fi] - float(np.median(jds))
        else:
            dt_days = (fi - mid) / n * 0.0625  # fallback: assume ~1.5h span
        xi = int(round(x + vx * dt_days))
        yi = int(round(y + vy * dt_days))
        img = cube[fi]
        if yi - half < 0 or xi - half < 0 or yi + half + 1 > img.shape[0] or xi + half + 1 > img.shape[1]:
            ax.set_title(f"f{fi} edge", fontsize=9)
            ax.axis("off")
            continue
        patch = img[yi - half:yi + half + 1, xi - half:xi + half + 1].astype(float)
        med = np.nanmedian(patch)
        ax.imshow(patch - med, origin="lower", cmap="gray", vmin=-vmax / 6, vmax=vmax, interpolation="nearest")
        ax.set_title(f"f{fi}", fontsize=9)
        ax.axvline(half, color="r", lw=0.3, alpha=0.5)
        ax.axhline(half, color="r", lw=0.3, alpha=0.5)
        ax.set_xticks([])
        ax.set_yticks([])
    for j in range(n, rows * cols):
        axes[j // cols, j % cols].axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=80)
    return out_path


if __name__ == "__main__":
    series = sys.argv[1]
    x, y, vx, vy = (float(a) for a in sys.argv[2:6])
    out = sys.argv[6] if len(sys.argv) > 6 else "/tmp/inspect-hit.png"
    print(render(series, x, y, vx, vy, out))
