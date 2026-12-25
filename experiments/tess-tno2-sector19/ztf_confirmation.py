"""Cross-archive confirmation pipeline: propagate TESS discovery candidates into ZTF archival geometry.

Stage 1 measures the fan geometry at real ZTF exposure epochs for one production
candidate, using only truth-free inputs: the scan metrics, tracklet response,
response plan, and the re-acquired discovery cutout WCS. The observer ephemeris
split matters: the discovery inversion needs the TESS spacecraft position (the
scan operated in TESS pixels), while propagation to ZTF epochs needs the
geocentric/topocentric Earth position. Using the TESS ephemeris at ZTF epochs
would misplace the fan by up to ~10 arcsec at TNO distances (TESS orbits up to
~0.0025 AU from geocenter; parallax at 40 AU is ~5000 arcsec/AU).
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import moving_followup as mf  # noqa: E402
import moving_followup_replan as replan  # noqa: E402
from orbit_fit import earth_heliocentric_equatorial  # noqa: E402
from tess_ephemeris import TessEphemeris  # noqa: E402

BASE = Path(__file__).parent
EPHEMERIS_CACHE = BASE / "tess-ephemeris-cache"
ACQUIRE_CACHE = BASE / "ztf-confirmation-acquire-cache"


class GeocentricEphemeris:
    """Ephemeris adapter exposing the TessEphemeris interface for Earth geocenter.

    ZTF is ground-based; the geocentric approximation is good to the observatory
    displacement (~6400 km ≈ 4e-5 AU → ~0.2 arcsec at 40 AU), which the oracle
    showed is inside the sub-arcsec scan tolerance budget only marginally; a
    topocentric refinement can be added here without interface changes.
    """

    def position_equatorial(self, jd):
        return np.array(earth_heliocentric_equatorial(float(jd)), dtype=float)

    def velocity_equatorial(self, jd):
        step = 0.25
        plus = np.array(earth_heliocentric_equatorial(float(jd) + step), dtype=float)
        minus = np.array(earth_heliocentric_equatorial(float(jd) - step), dtype=float)
        return (plus - minus) / (2.0 * step)


def load_json(path):
    return json.loads(Path(path).read_text())


def ensure_discovery_wcs(scan_metrics, cache_dir=ACQUIRE_CACHE):
    """Re-acquire the discovery cutout so the WCS matches production inputs.

    The raw discovery FITS was purged by disk management; TESScut cutouts are
    deterministic given (ra, dec, size, sector), so re-downloading restores the
    exact WCS the scan used. The scan records fits_sha256 for provenance but
    bit-identity is not required — only the astrometric calibration is consumed.
    """
    from astropy.wcs import WCS
    from astropy.io import fits
    from astro_discovery.mining.tesscut import acquire_tess_cutout

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    sector = int(scan_metrics.get("sector") or scan_metrics.get("scan_sector") or 0)
    if not sector:
        # fall back: the scan metrics do not always record the sector id; the
        # response plan epochs record it per target. Caller passes discovery sector.
        raise ValueError("scan metrics lack sector id; pass discovery_sector")
    size = int(scan_metrics["cutout_shape"][0])
    # cache key must include the sky center: different fields share sector+size, and
    # reusing another field's tesscut silently applies its WCS to the wrong sky
    # (Devin Review finding, would have poisoned every same-sector batch scan)
    out = cache_dir / f"discovery-s{sector}-{size}px-{float(scan_metrics['center_ra']):.4f}-{float(scan_metrics['center_dec']):.4f}.fits"
    wcs_json = cache_dir / (out.stem + ".wcs.json")
    for _attempt in range(3):
        if wcs_json.exists():
            try:
                hdr = json.loads(wcs_json.read_text())
                # a warm header cache makes any leftover bulk cutout dead weight
                out.unlink(missing_ok=True)
                return WCS(hdr).celestial, out
            except Exception:
                wcs_json.unlink(missing_ok=True)  # fall through to the fits path
        if not out.exists():
            acquire_tess_cutout(
                float(scan_metrics["center_ra"]), float(scan_metrics["center_dec"]),
                size, sector, out,
            )
        try:
            with fits.open(out) as hdul:
                w = WCS(hdul[2].header).celestial
                # the multi-hundred-MB cutout exists only for its astrometric header:
                # persist the WCS keys as json and delete the bulk file immediately —
                # batch scans otherwise fill the disk with single-use cutouts
                hdr = {k: v for k, v in hdul[2].header.items()
                       if isinstance(v, (int, float, str)) and len(str(v)) < 70}
        except FileNotFoundError:
            # a concurrent shard consumed and deleted the shared cutout between
            # the exists() check and the open; retry — its wcs json should appear
            continue
        tmp_json = wcs_json.parent / (wcs_json.name + ".tmp")
        tmp_json.write_text(json.dumps(hdr))
        tmp_json.replace(wcs_json)  # atomic: readers never see a partial header
        out.unlink(missing_ok=True)
        return w, out
    raise FileNotFoundError(f"discovery cutout cache unstable for {out}")


def fan_geometry_at_epoch(detection, scan_metrics, discovery_wcs, tess_ephemeris,
                          geo_ephemeris, tangent_reference, target_epoch_btjd, rho_grid):
    """Propagate the distance-parameterized fan to one epoch.

    Inversion uses the TESS ephemeris at the discovery epoch; propagation uses
    the geocentric ephemeris at the (ZTF) target epoch. Since scan_truth_from_detection
    evaluates the observer path only at the discovery reference epoch and
    propagate_truth_at_epoch only at the target epoch, a single combined ephemeris
    object cannot serve both; we invert with TESS then propagate with geocentric.
    """
    points = []
    for rho in rho_grid:
        state = mf.scan_truth_from_detection(
            detection, scan_metrics, discovery_wcs, tess_ephemeris, tangent_reference,
            distance_au=float(rho),
        )
        # scan-corrected linear propagation, geocentric observer at target epoch
        xi = state["heliocentric_reference_xi_deg"] + state["heliocentric_rate_xi_deg_day"] * (
            float(target_epoch_btjd) - state["reference_epoch_btjd"])
        eta = state["heliocentric_reference_eta_deg"] + state["heliocentric_rate_eta_deg_day"] * (
            float(target_epoch_btjd) - state["reference_epoch_btjd"])
        jd = float(target_epoch_btjd) + 2457000.0
        ep = mf.observer_projection(geo_ephemeris, jd, tangent_reference)
        parallax = float(state["parallax_deg"])
        xi_app = xi - parallax * float(ep[0])
        eta_app = eta - parallax * float(ep[1])
        cos_dec = np.cos(np.radians(tangent_reference["dec_deg"]))
        ra = (float(tangent_reference["ra_deg"]) + xi_app / cos_dec) % 360.0
        dec = float(tangent_reference["dec_deg"]) + eta_app
        points.append({
            "model": "scan-corrected-linear",
            "rho_au": float(rho),
            "xi_deg": float(xi_app),
            "eta_deg": float(eta_app),
            "ra_deg": ra,
            "dec_deg": dec,
        })
    return points


def main():
    print("library module; use ztf_confirmation_fan.py for the stage-1 driver")


if __name__ == "__main__":
    main()
