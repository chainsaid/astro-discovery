"""Pre-populate Gaia DR3 scan caches from the MAST mirror while the ESA archive is down.

Reproduces exactly the cone query matched_filter_scan would issue: same center
(FITS pixel-center world position), same radius (cutout half-diagonal plus
halo), same columns, same ECSV metadata keys, so gaia_cache_matches accepts
the cache and no ESA query is attempted.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table
from astroquery.mast import Catalogs

from gaia_starfield import query_radius_deg
from gaia_starfield import load_tess_cutout  # noqa: E402

V2_ROOT = Path(__file__).parent / "mining-runs/ecliptic-multiepoch-pilot-v2"
COLUMNS = ["DESIGNATION", "phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag", "ra", "dec", "pmra", "pmdec", "ref_epoch"]


def mast_cone(center, radius_deg):
    result = Catalogs.query_region(center, radius=radius_deg * u.deg, catalog="GaiaDR3")
    keep = {}
    lower = {name.lower(): name for name in result.colnames}
    for col in COLUMNS:
        src = lower.get(col.lower())
        keep[col] = result[src] if src is not None else np.full(len(result), np.nan)
    table = Table(keep)
    return table


def main():
    config = json.loads((Path(__file__).parent / "mining-pilot-ecliptic-multiepoch-v2.json").read_text())
    done = skipped = failed = 0
    for field in config["fields"]:
        for epoch in field["epochs"]:
            fits_path = V2_ROOT / "fields" / field["label"] / "raw" / f"{epoch['label']}.fits"
            cache_path = V2_ROOT / "fields" / field["label"] / "scans" / epoch["label"] / "gaia-dr3-cache.ecsv"
            if not fits_path.is_file():
                skipped += 1
                continue
            if cache_path.is_file():
                skipped += 1
                continue
            try:
                flux, time, wcs, meta = load_tess_cutout(fits_path, bin_hours=3.0)
                ny, nx = (int(x) for x in flux.shape[1:])
                center_xy = np.array([[(nx - 1) / 2, (ny - 1) / 2]])
                center = SkyCoord(*wcs.all_pix2world(center_xy, 0)[0], unit=u.deg, frame="icrs")
                radius = query_radius_deg(flux.shape[1:])
                table = mast_cone(center, radius)
                table.meta["query_center_ra_deg"] = float(center.ra.deg)
                table.meta["query_center_dec_deg"] = float(center.dec.deg)
                table.meta["query_radius_deg"] = float(radius)
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                table.write(cache_path, format="ascii.ecsv", overwrite=True)
                done += 1
                print(f"{field['label']}/{epoch['label']}: {len(table)} rows", flush=True)
            except Exception as exc:
                failed += 1
                print(f"{field['label']}/{epoch['label']}: FAIL {type(exc).__name__} {exc}", flush=True)
    print(json.dumps({"written": done, "skipped": skipped, "failed": failed}))


if __name__ == "__main__":
    main()
