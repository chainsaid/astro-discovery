"""Triage scan hits: convert pixel positions to sky coordinates, crossmatch
against SkyBoT known objects, classify each hit as KNOWN (positive control)
or UNKNOWN (discovery lead)."""
import json
import sys
from pathlib import Path

import numpy as np
from astropy.time import Time
from astropy.wcs import WCS
from astropy.io.fits import Header

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_skybot import skybot_cone


def load_wcs(meta):
    hdr = {}
    for k, v in meta["wcs_header"].items():
        try:
            hdr[k] = str(v)[:68] if isinstance(v, str) else v
        except Exception:
            pass
    h = Header()
    for k, v in hdr.items():
        try:
            h[k] = v
        except Exception:
            pass
    return WCS(h)


def hit_sky_positions(hit, metas, tau, ref_jd):
    """A scan hit gives position (x,y) at the reference epoch in the cube
    reference grid (ep0 WCS). Convert to sky at reference epoch."""
    meta0 = metas[0]
    w = load_wcs(meta0)
    ox, oy = meta0["cutout_origin_in_ccd"]
    ra, dec = w.all_pix2world(ox + hit["x"], oy + hit["y"], 0)
    return float(ra), float(dec)


def static_aperture_flux(series_dir, x, y, half=2):
    """Aperture flux of the static (median-over-frames) sky image at a cube
    position. Moving objects contribute ~1/nframes and wash out; bright or
    extended static sources (the subtraction-dipole artifact class) stand out.
    Empirical calibration on 2012-10-20: artifact positions 38-91, random sky
    p99 ~2.7."""
    cube_file = Path(series_dir) / "residual-cube.npz"
    if not cube_file.exists():
        return None
    static = getattr(static_aperture_flux, "_cache", None)
    if static is None or getattr(static_aperture_flux, "_cache_key", None) != str(cube_file):
        z = np.load(cube_file)
        cube = z["cube"] if "cube" in z else None
        if cube is None:
            return None
        static = np.nanmedian(cube, axis=0)
        static_aperture_flux._cache = static
        static_aperture_flux._cache_key = str(cube_file)
    xi, yi = int(round(x)), int(round(y))
    if yi - half < 0 or xi - half < 0 or yi + half + 1 > static.shape[0] or xi + half + 1 > static.shape[1]:
        return None
    return float(np.nansum(static[yi - half:yi + half + 1, xi - half:xi + half + 1]))


STATIC_FLUX_VETO = 10.0


def triage(hits_file, series_dir, match_radius_arcsec=60):
    series_dir = Path(series_dir)
    scan = json.loads(Path(hits_file).read_text())
    idxp = series_dir / "series-index.json"
    if idxp.exists():
        # the scan ran on the index-defined frame set; triage must use the
        # same frames or sky positions and median times shift between them
        metas = json.loads(idxp.read_text())
    else:
        metas = [json.loads(p.read_text()) for p in sorted(series_dir.glob("cutout-*.json"))]
    rows = []
    # Memoize cone queries by position: a real mover smears across tens of
    # adjacent velocity rows at nearly constant position, so raw hit lists
    # are ~20x redundant and SkyBoT is slow/rate-limited.
    cone_cache = {}
    for hit in scan["hits"]:
        ra, dec = hit_sky_positions(hit, metas, None, None)
        jds = [Time(mm["date_obs"].replace(" ", "T")[:19], format="isot").jd for mm in metas]
        t0 = Time(float(np.median(jds)), format="jd")
        key = (round(ra, 5), round(dec, 5))
        if key not in cone_cache:
            cone_cache[key] = skybot_cone(ra, dec, t0.jd, match_radius_arcsec)
        data = cone_cache[key]
        # Failure vs success-in-a-wrapper: a dict response is a failure only
        # when it carries no list-valued payload key or an explicit error flag.
        if isinstance(data, dict):
            has_payload = any(isinstance(v, list) for v in data.values())
            flag = data.get("flag", data.get("status", 1))
            try:
                flag_ok = int(flag) > 0
            except (TypeError, ValueError):
                flag_ok = True
            raw_failed = (not has_payload) or (not flag_ok)
        else:
            raw_failed = data is None
        # SkyBoT inconsistently returns a bare list or a wrapping dict; normalize.
        if isinstance(data, dict):
            for key in ("data", "objects", "results", "list"):
                if isinstance(data.get(key), list):
                    data = data[key]
                    break
            else:
                data = []
        matches = []
        for m in (data or []):
            if not isinstance(m, dict) or "Name" not in m:
                continue
            matches.append({"name": m["Name"], "vmag": m["VMag (mag)"],
                            "class": m["Class"], "dist_arcsec": float(m["d (arcsec)"])})
        hit2 = dict(hit)
        hit2["ra"] = ra
        hit2["dec"] = dec
        hit2["skybot_matches"] = matches
        # Distinguish a failed lookup (network error, skybot flag -1) from a
        # successfully checked empty cone: only the latter is a real UNKNOWN.
        lookup_failed = raw_failed
        hit2["static_flux"] = static_aperture_flux(series_dir, hit["x"], hit["y"])
        on_static = hit2["static_flux"] is not None and hit2["static_flux"] > STATIC_FLUX_VETO
        # The static veto is independent of the catalog lookup: an artifact
        # is an artifact whether or not SkyBoT answered.
        if on_static and not matches:
            hit2["verdict"] = "STATIC_ARTIFACT"
        else:
            hit2["verdict"] = "KNOWN" if matches else ("UNCHECKED" if lookup_failed else "UNKNOWN")
        rows.append(hit2)
    return rows


if __name__ == "__main__":
    rows = triage(sys.argv[1], sys.argv[2])
    for r in rows:
        ms = ", ".join(f"{m['name']}(V{m['vmag']},{m['dist_arcsec']:.0f}as)" for m in r["skybot_matches"])
        print(f"{r['verdict']}: robust {r['snr']:.1f} v({r['vx']:.0f},{r['vy']:.0f}) "
              f"ra {r['ra']:.5f} dec {r['dec']:.5f} {ms}")
