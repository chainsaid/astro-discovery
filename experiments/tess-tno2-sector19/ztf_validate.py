"""Validate the frozen TESS candidate chain in independent public ZTF images.

The archival ephemeris is extrapolated from the already-frozen blind TESS chain.
ZTF metadata and pixels are then searched without using the published benchmark
track; truth positions are attached only after the measurement for diagnostics.
"""
import argparse
import csv
import io
import hashlib
import json
import re
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from matplotlib.path import Path as MplPath
from scipy.ndimage import gaussian_filter, map_coordinates, shift

import link_epochs as le

# Output validation cutouts use one common tangent-plane pixel orientation.
# Exposure-specific WCS rotation is removed when pixels are resampled.
ZTF_OUTPUT_CD_DEG_PIXEL = np.array([
    [-0.000281209207615, 6.597879058503e-06],
    [-6.560287876307e-06, -0.0002812020302184],
])


def palomar_night_key(jd):
    """Group exposures by Palomar observing night using a daytime UTC boundary."""
    return int(np.floor(float(jd) - 8.0 / 24.0))


def ztf_obsjds_to_tdb(values):
    """Convert ZTF UTC observation Julian days to the TDB ephemeris time scale."""
    return Time(np.asarray(values, dtype=float), format="jd", scale="utc").tdb.jd


def ztf_obsjd_to_tdb(jd):
    """Convert ZTF's UTC observation Julian day to the TDB ephemeris time scale."""
    return float(ztf_obsjds_to_tdb([jd])[0])


def project_tangent(ra, dec, ra_ref, dec_ref):
    cos_dec = np.cos(np.radians(dec_ref))
    dra = (ra - ra_ref + 180.0) % 360.0 - 180.0
    return dra * cos_dec, dec - dec_ref


def select_chain_for_archive(link_metrics, physical_chain_rank=1):
    """Select one ranked physical production chain for archive validation."""
    rank = int(physical_chain_rank)
    if rank < 1:
        raise ValueError("physical_chain_rank must be positive")
    rows = link_metrics.get("top_physical_chains") or []
    matches = [row for row in rows if int(row.get("physical_chain_rank", -1)) == rank]
    if len(matches) == 1:
        return matches[0]
    if rank == 1 and not rows and link_metrics.get("top_physical_chain"):
        return link_metrics["top_physical_chain"]
    raise ValueError(f"chain metrics do not contain exactly one physical chain rank {rank}")


def ephemeris_candidate_set(link_metrics):
    """Choose the ranked scan-candidate population appropriate for a chain artifact."""
    if link_metrics.get("schema") == "astro-moving-followup-ztf-chain-adapter-v1":
        return "moving_followup_scan_state"
    return link_metrics.get("candidate_set", "forward_time")


def load_quadratic_ephemeris(link_metrics_path, fits_metrics_epochs, physical_chain_rank=1):
    """Fit quadratic heliocentric motion plus parallax to the frozen top chain."""
    link_metrics = json.loads(Path(link_metrics_path).read_text(encoding="utf-8"))
    top = select_chain_for_archive(link_metrics, physical_chain_rank=physical_chain_rank)
    candidate_set = ephemeris_candidate_set(link_metrics)
    epochs = [
        le.load_epoch(label, Path(fits_path), Path(metrics_path), 10, candidate_set=candidate_set)
        for label, fits_path, metrics_path in fits_metrics_epochs
    ]
    ra_ref = float(np.mean([epoch["crval"][0] for epoch in epochs]))
    dec_ref = float(np.mean([epoch["crval"][1] for epoch in epochs]))
    east, north = le.tangent_basis(ra_ref, dec_ref)
    for epoch in epochs:
        projection, derivative = le.earth_projection_and_derivative(
            epoch["reference_epoch_btjd"], east, north
        )
        epoch["earth_projection_au"] = projection
        epoch["earth_derivative_au_day"] = derivative
    le.add_tangent_coordinates(epochs, ra_ref, dec_ref)

    chain = []
    for epoch in epochs:
        rank = top["epoch_ranks"][epoch["label"]]
        chain.append(next(c for c in epoch["candidates"] if c["rank"] == rank))

    ref0 = epochs[0]["reference_epoch_btjd"]
    rows = []
    values = []
    sigmas = []
    for candidate, epoch in zip(chain, epochs):
        dt = epoch["reference_epoch_btjd"] - ref0
        for dim, pos_key, vel_key in [
            (0, "xi_deg", "vxi_deg_day"),
            (1, "eta_deg", "veta_deg_day"),
        ]:
            row = np.zeros(7)
            row[dim] = 1.0
            row[dim + 2] = dt
            row[dim + 4] = 0.5 * dt * dt
            row[6] = -epoch["earth_projection_au"][dim]
            rows.append(row)
            values.append(candidate[pos_key])
            sigmas.append(0.003)

            row = np.zeros(7)
            row[dim + 2] = 1.0
            row[dim + 4] = dt
            row[6] = -epoch["earth_derivative_au_day"][dim]
            rows.append(row)
            values.append(candidate[vel_key])
            sigmas.append(0.0002)
    design = np.array(rows)
    values = np.array(values)
    sigmas = np.array(sigmas)
    coefficients = np.linalg.lstsq(design / sigmas[:, None], values / sigmas, rcond=None)[0]
    residuals = (design @ coefficients - values) / sigmas
    return {
        "coefficients": coefficients,
        "ra_ref": ra_ref,
        "dec_ref": dec_ref,
        "reference_epoch_btjd": ref0,
        "earth_projection_basis": (east, north),
        "chi2": float(np.sum(residuals**2)),
        "dof": int(len(values) - len(coefficients)),
        "distance_au": float(57.29577951308232 / coefficients[6]),
    }


TAP_SYNC = "https://irsa.ipac.caltech.edu/TAP/sync"
ZTF_TAP_COLUMNS = (
    "infobits,field,ccdid,qid,rcid,fid,filtercode,pid,nid,expid,itid,imgtype,imgtypecode,"
    "obsdate,obsjd,exptime,filefracday,seeing,airmass,moonillf,moonesb,maglimit,"
    "crpix1,crpix2,crval1,crval2,cd11,cd12,cd21,cd22,ra,dec,"
    "ra1,dec1,ra2,dec2,ra3,dec3,ra4,dec4,ipac_pub_date,ipac_gid"
)


def predict_position(ephemeris, jd):
    btjd = jd - 2457000.0
    dt = btjd - ephemeris["reference_epoch_btjd"]
    c = ephemeris["coefficients"]
    xi = c[0] + c[2] * dt + 0.5 * c[4] * dt * dt
    eta = c[1] + c[3] * dt + 0.5 * c[5] * dt * dt
    east, north = ephemeris["earth_projection_basis"]
    projection = le.earth_projection(btjd, east, north)
    xi -= c[6] * projection[0]
    eta -= c[6] * projection[1]
    cos_dec = np.cos(np.radians(ephemeris["dec_ref"]))
    return ephemeris["ra_ref"] + xi / cos_dec, ephemeris["dec_ref"] + eta


def ztf_metadata_query_error(text):
    if "QUERY_STATUS" not in text:
        return None
    pattern = re.compile(
        r'<(?:INFO|PARAM)\b(?=[^>]*\bname=["\']QUERY_STATUS["\'])(?=[^>]*\bvalue=["\']ERROR["\'])[^>]*(?:/>|>(.*?)</(?:INFO|PARAM)>)',
        re.IGNORECASE | re.DOTALL,
    )
    match = pattern.search(text)
    if match is None:
        return None
    detail = re.sub(r"<[^>]+>", " ", match.group(1) or "")
    detail = " ".join(detail.split())
    if detail:
        return detail[:240]
    return "IRSA returned a VOTable error document"


def query_ztf_metadata(ra, dec, size_deg, jd_min, jd_max, cache_path):
    query = {
        "ra": round(float(ra), 6),
        "dec": round(float(dec), 6),
        "size_deg": round(float(size_deg), 4),
        "jd_min": round(float(jd_min), 5),
        "jd_max": round(float(jd_max), 5),
    }
    query_path = cache_path.with_name(cache_path.name + ".query.json")
    cache_matches = False
    if cache_path.exists() and query_path.exists():
        try:
            cache_matches = json.loads(query_path.read_text(encoding="utf-8")) == query
        except json.JSONDecodeError:
            cache_matches = False
    if cache_matches:
        text = cache_path.read_text(encoding="utf-8")
        if ztf_metadata_query_error(text) is not None:
            cache_matches = False
    if not cache_matches:
        params = {
            "POS": f"{ra:.6f},{dec:.6f}",
            "SIZE": f"{size_deg:.4f}",
            "ct": "csv",
            "WHERE": f"obsjd between {jd_min:.5f} and {jd_max:.5f}",
        }
        url = "https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci?" + urllib.parse.urlencode(params)
        text = urllib.request.urlopen(url, timeout=120).read().decode()
        query_error = ztf_metadata_query_error(text)
        if query_error is not None:
            raise RuntimeError(f"ZTF metadata query failed: {query_error}")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(text, encoding="utf-8")
        query_path.write_text(json.dumps(query, sort_keys=True), encoding="utf-8")
    return parse_ztf_metadata_rows(text)


def parse_ztf_metadata_rows(text):
    rows = list(csv.DictReader(io.StringIO(text)))
    for row in rows:
        for key in ["obsjd", "seeing", "maglimit", "exptime", "ra", "dec"]:
            row[key] = float(row[key])
        for key in ["infobits", "field", "ccdid", "qid"]:
            row[key] = int(row[key])
    return rows


def query_ztf_metadata_tap(ra, dec, size_deg, jd_min, jd_max, cache_path, fields=None, timeout=240):
    """Query current ZTF image metadata through IRSA TAP.

    Explicit field lists remain available for fixed-target archival experiments.
    Without them, use a padded exposure-center RA/Dec box appropriate for a
    generalized moving candidate and filter exact quadrant footprints locally.
    """
    fields = None if fields is None else tuple(int(field) for field in fields)
    query = {
        "service": "tap",
        "ra": round(float(ra), 6),
        "dec": round(float(dec), 6),
        "size_deg": round(float(size_deg), 4),
        "jd_min": round(float(jd_min), 5),
        "jd_max": round(float(jd_max), 5),
        "fields": None if fields is None else list(fields),
    }
    query_path = cache_path.with_name(cache_path.name + ".query.json")
    cache_matches = False
    if cache_path.exists() and query_path.exists():
        try:
            cache_matches = json.loads(query_path.read_text(encoding="utf-8")) == query
        except json.JSONDecodeError:
            cache_matches = False
    if cache_matches:
        text = cache_path.read_text(encoding="utf-8")
        if not text.startswith("infobits,field,"):
            cache_matches = False
    if not cache_matches:
        spatial = ""
        if fields is None:
            # ZTF quadrant footprints extend about half a degree beyond their centers;
            # pad the exposure-center box, then filter exact quadrant corners locally.
            half_width = 0.5 * float(size_deg) + 0.5
            cosdec = max(abs(np.cos(np.radians(float(dec)))), 0.2)
            ra_width = min(360.0, 2.0 * half_width / cosdec)
            ra_min = (float(ra) - 0.5 * ra_width) % 360.0
            ra_max = (float(ra) + 0.5 * ra_width) % 360.0
            dec_min = max(-90.0, float(dec) - half_width)
            dec_max = min(90.0, float(dec) + half_width)
            if ra_width >= 360.0:
                spatial = f"and dec between {dec_min:.7f} and {dec_max:.7f} "
            else:
                if ra_min <= ra_max:
                    ra_clause = f"ra between {ra_min:.7f} and {ra_max:.7f}"
                else:
                    ra_clause = f"(ra >= {ra_min:.7f} or ra <= {ra_max:.7f})"
                spatial = f"and {ra_clause} and dec between {dec_min:.7f} and {dec_max:.7f} "
        else:
            field_list = ",".join(str(field) for field in fields)
            spatial = f"and field in ({field_list}) "
        sql = (
            f"select {ZTF_TAP_COLUMNS} from ztf.ztf_current_meta_sci "
            f"where obsjd between {float(jd_min):.5f} and {float(jd_max):.5f} "
            f"{spatial}order by obsjd,field,rcid"
        )
        url = TAP_SYNC + "?" + urllib.parse.urlencode({"query": sql, "format": "csv"})
        text = urllib.request.urlopen(url, timeout=int(timeout)).read().decode()
        if not text.startswith("infobits,field,"):
            raise RuntimeError(f"ZTF TAP metadata query did not return CSV: {' '.join(text[:240].split())}")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(text, encoding="utf-8")
        query_path.write_text(json.dumps(query, sort_keys=True), encoding="utf-8")
    return parse_ztf_metadata_rows(text)


def footprint_contains(row, ra, dec):
    cos_dec = np.cos(np.radians(dec))
    corners = []
    for i in range(1, 5):
        corner_ra = float(row[f"ra{i}"])
        # unwrap near the query RA: quadrants straddling 0/360 otherwise produce
        # inside-out polygons and valid exposures get skipped before download
        corner_ra = ra + ((corner_ra - ra + 180.0) % 360.0 - 180.0)
        corners.append((corner_ra * cos_dec, float(row[f"dec{i}"])))
    return bool(MplPath(corners).contains_point((ra * cos_dec, dec)))


def ztf_product_url(row, ra, dec, size_arcsec, product="sciimg.fits"):
    year = row["obsdate"][:4]
    mmdd = row["obsdate"][5:7] + row["obsdate"][8:10]
    frac = row["filefracday"][-6:]
    filename = (
        f"ztf_{row['filefracday']}_{row['field']:06d}_{row['filtercode']}_"
        f"c{row['ccdid']:02d}_o_q{row['qid']}_{product}"
    )
    query = urllib.parse.urlencode({
        "center": f"{ra:.6f},{dec:.6f}",
        "size": f"{size_arcsec}arcsec",
        "gzip": "false",
    })
    return (
        f"https://irsa.ipac.caltech.edu/ibe/data/ztf/products/sci/"
        f"{year}/{mmdd}/{frac}/{filename}?{query}"
    )


def download_cutout(row, ra, dec, size_arcsec, cache_dir, product="sciimg.fits"):
    product_tag = "diff" if "diff" in product else "sci"
    name = (
        f"ztf_{row['filefracday']}_{row['field']:06d}_{row['filtercode']}_"
        f"c{row['ccdid']:02d}_q{row['qid']}_{ra:.5f}_{dec:.5f}_{size_arcsec}_{product_tag}.fits"
    )
    path = cache_dir / name
    missing_marker = cache_dir / (name + ".missing")
    if missing_marker.exists():
        raise FileNotFoundError(f"previously missing: {name}")
    if not path.exists():
        url = ztf_product_url(row, ra, dec, size_arcsec, product=product)
        last_error = None
        for attempt in range(4):
            try:
                data = urllib.request.urlopen(url, timeout=120).read()
                break
            except urllib.error.HTTPError as exc:
                last_error = exc
                # 4xx is permanent for a fixed URL, and the cutout service answers 500
                # for off-silicon positions (verified: the same product exists with 200
                # when no cutout params are given). Both are position/URL-permanent, so
                # retrying just burns backoff per missing exposure — the dominant batch
                # throughput cost. Negative-cache and move on. 502/503 stay retryable.
                # 429 (rate limit) and 408 are transient: never negative-cache them
                if (400 <= exc.code < 500 and exc.code not in (408, 429)) or exc.code == 500:
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    missing_marker.write_text(str(exc.code))
                    raise
                time.sleep(1.5 * (attempt + 1))
            except Exception as exc:
                last_error = exc
                time.sleep(1.5 * (attempt + 1))
        else:
            raise last_error
        cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        time.sleep(0.4)
    return path


def robust_mad(values):
    values = np.asarray(values)
    return float(1.4826 * np.nanmedian(np.abs(values - np.nanmedian(values))))


def crop_or_pad_center(image, output_shape):
    out = np.full(output_shape, np.nan)
    center_y = (image.shape[0] - 1) / 2.0
    center_x = (image.shape[1] - 1) / 2.0
    out_center_y = (output_shape[0] - 1) / 2.0
    out_center_x = (output_shape[1] - 1) / 2.0
    for oy in range(output_shape[0]):
        iy = int(round(center_y + oy - out_center_y))
        if not 0 <= iy < image.shape[0]:
            continue
        for ox in range(output_shape[1]):
            ix = int(round(center_x + ox - out_center_x))
            if 0 <= ix < image.shape[1]:
                out[oy, ox] = image[iy, ix]
    return out


def read_aligned_cutout(path, ra, dec, output_shape):
    with fits.open(path) as hdul:
        hdu = next(h for h in hdul if h.data is not None)
        image = np.asarray(hdu.data, dtype=float)
        header = hdu.header
        wcs = WCS(header).celestial
    x, y = wcs.world_to_pixel_values(ra, dec)
    yy, xx = np.indices(output_shape, dtype=float)
    center_y = (output_shape[0] - 1) / 2.0
    center_x = (output_shape[1] - 1) / 2.0
    pixel_offsets = np.vstack([(xx - center_x).ravel(), (yy - center_y).ravel()])
    world_offsets = ZTF_OUTPUT_CD_DEG_PIXEL @ pixel_offsets
    cosdec = np.cos(np.radians(float(dec)))
    ra_grid = float(ra) + world_offsets[0] / max(float(cosdec), 1e-12)
    dec_grid = float(dec) + world_offsets[1]
    input_x, input_y = wcs.world_to_pixel_values(ra_grid, dec_grid)
    aligned = map_coordinates(
        image,
        [np.asarray(input_y).reshape(output_shape), np.asarray(input_x).reshape(output_shape)],
        order=1,
        mode="constant",
        cval=np.nan,
        prefilter=False,
    )
    zp = float(header.get("MAGZP", 26.0))
    aligned = aligned * 10.0 ** (-0.4 * (zp - 26.0))
    aligned = aligned - np.nanmedian(aligned)
    return aligned, {
        "magzp": zp,
        "pixel_x": float(x),
        "pixel_y": float(y),
        "resampled_to_common_tangent_frame": True,
    }


def aperture_grid_scores(image, radius=3.0, step=8, search_radius=55):
    yy, xx = np.indices(image.shape)
    cy = (image.shape[0] - 1) / 2.0
    cx = (image.shape[1] - 1) / 2.0
    inside = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2
    rows = []
    ys = np.arange(max(step, cy - search_radius), min(image.shape[0], cy + search_radius + 1), step)
    xs = np.arange(max(step, cx - search_radius), min(image.shape[1], cx + search_radius + 1), step)
    smoothed = gaussian_filter(np.nan_to_num(image, nan=0.0), 0.7)
    weight = gaussian_filter(np.isfinite(image).astype(float), 0.7)
    with np.errstate(invalid="ignore", divide="ignore"):
        normalized = smoothed / weight
    normalized[weight < 0.5] = np.nan
    for y in ys:
        for x in xs:
            dx = x - cx
            dy = y - cy
            if dx * dx + dy * dy > search_radius ** 2:
                continue
            shifted = shift(normalized, (cy - y, cx - x), order=0, mode="constant", cval=np.nan, prefilter=False)
            rows.append({"x": float(x - cx), "y": float(y - cy), "flux": float(np.nansum(shifted[inside]))})
    fluxes = np.array([row["flux"] for row in rows])
    center_flux = float(np.nansum(normalized[inside]))
    median = float(np.nanmedian(fluxes))
    sigma = robust_mad(fluxes)
    for row in rows:
        row["z"] = float((row["flux"] - median) / sigma) if sigma else None
    center_z = float((center_flux - median) / sigma) if sigma else None
    peak = max(rows, key=lambda row: -np.inf if row["z"] is None else row["z"])
    return {
        "center_flux": center_flux,
        "center_z": center_z,
        "peak": peak,
        "aperture_median": median,
        "aperture_mad": sigma,
        "grid_count": len(rows),
    }


def download_one(row, ra, dec, size_arcsec, cache_dir, product):
    try:
        return row, ra, dec, download_cutout(row, ra, dec, size_arcsec, cache_dir, product=product), None
    except Exception as exc:
        return row, ra, dec, None, str(exc)[:160]


def process_group(rows, ephemeris, cache_dir, size_arcsec, product="sciimg.fits", download=True, min_exposures=3):
    shape = (int(size_arcsec) - 20, int(size_arcsec) - 20)
    images = []
    used = []
    failures = []
    eligible = []
    for row in rows:
        row.setdefault("jd_tdb", ztf_obsjd_to_tdb(row["obsjd"]))
        ra, dec = predict_position(ephemeris, row["jd_tdb"])
        if footprint_contains(row, ra, dec):
            eligible.append((row, ra, dec))
    if download:
        with ThreadPoolExecutor(max_workers=2) as executor:
            downloaded = list(executor.map(
                lambda item: download_one(item[0], item[1], item[2], size_arcsec, cache_dir, product),
                eligible,
            ))
    else:
        downloaded = []
    for row, ra, dec, path, error in downloaded:
        if error is not None:
            failures.append({"pid": row["pid"], "error": error})
            continue
        try:
            aligned, meta = read_aligned_cutout(path, ra, dec, shape)
        except Exception as exc:
            failures.append({"pid": row["pid"], "error": str(exc)[:160]})
            continue
        images.append(aligned)
        used.append({
            "pid": row["pid"], "obsjd": row["obsjd"], "jd_tdb": row["jd_tdb"], "obsdate": row["obsdate"],
            "ra_pred": float(ra), "dec_pred": float(dec), "seeing": row["seeing"],
            "maglimit": row["maglimit"], "field": row["field"], "ccdid": row["ccdid"], "qid": row["qid"],
            "filtercode": row.get("filtercode"), "infobits": int(row.get("infobits", 0)),
            "cd11": float(row["cd11"]), "cd12": float(row["cd12"]),
            "cd21": float(row["cd21"]), "cd22": float(row["cd22"]),
            **meta,
        })
    if len(images) < int(min_exposures):
        return {"exposure_count": len(images), "used": used, "failures": failures}
    cube = np.array(images)
    obsjd = np.array([item["obsjd"] for item in used])
    jd_tdb = np.array([item["jd_tdb"] for item in used])
    if len(images) < 3:
        return {
            "exposure_count": len(images),
            "used": used,
            "failure_count": len(failures),
            "failures": failures[:10],
            "cube": cube,
            "obsjd": obsjd,
            "jd_tdb": jd_tdb,
            "stack_note": "cube retained for posterior scanning; fewer than three exposures are insufficient for the robust stacked-image diagnostic",
        }
    finite = np.isfinite(cube)
    # Inverse-variance weight each difference image by its empirical robust noise.
    noise = np.array([robust_mad(image[np.isfinite(image)]) for image in cube])
    noise = np.maximum(noise, np.nanmedian(noise) * 0.5)
    inverse_variance = 1.0 / noise**2
    # Clipped inverse-variance weighted mean in the moving frame preserves the co-aligned
    # moving source while limiting subtraction residuals and cosmic-ray-like artifacts.
    pixel_median = np.nanmedian(np.where(finite, cube, np.nan), axis=0)
    pixel_mad = 1.4826 * np.nanmedian(np.abs(cube - pixel_median), axis=0)
    clipped = np.where(np.abs(cube - pixel_median) <= 4.0 * np.maximum(pixel_mad, 1e-6), cube, np.nan)
    finite = np.isfinite(clipped)
    count = finite.sum(axis=0)
    weight_cube = np.where(finite, inverse_variance[:, None, None], 0.0)
    weight_sum = weight_cube.sum(axis=0)
    stacked = np.sum(np.where(finite, clipped * inverse_variance[:, None, None], 0.0), axis=0) / np.maximum(weight_sum, 1e-12)
    stacked[count < max(3, int(0.6 * len(images)))] = np.nan
    scores = aperture_grid_scores(stacked)
    return {
        "exposure_count": len(images),
        "used": used,
        "failure_count": len(failures),
        "failures": failures[:10],
        "scores": scores,
        "stacked": stacked,
        "cube": cube,
        "obsjd": np.array([item["obsjd"] for item in used]),
        "jd_tdb": np.array([item["jd_tdb"] for item in used]),
    }


def select_rows(rows, filtercode, jd_min, jd_max, max_seeing=2.5, min_maglimit=20.0):
    unique = {}
    for row in rows:
        if row["filtercode"] != filtercode or row["infobits"] != 0:
            continue
        if not (jd_min <= row["obsjd"] <= jd_max):
            continue
        if row["seeing"] >= max_seeing or row["maglimit"] < min_maglimit:
            continue
        key = (row["filefracday"], row["field"], row["ccdid"], row["qid"])
        unique[key] = row
    return list(unique.values())


def automatic_jd_window(fits_metrics_epochs, window_epoch_label, pad_days=2.0):
    """Derive a ZTF metadata window from one scan epoch's actual time-offset range."""
    matches = [row for row in fits_metrics_epochs if row[0] == window_epoch_label]
    if len(matches) != 1:
        raise ValueError(f"automatic ZTF window requires exactly one epoch named {window_epoch_label!r}")
    label, _fits_path, metrics_path = matches[0]
    metrics = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    reference = float(metrics["reference_epoch_btjd"])
    offsets = metrics.get("time_offset_range_days") or [-12.5, 12.5]
    jd_min = 2457000.0 + reference + float(min(offsets)) - float(pad_days)
    jd_max = 2457000.0 + reference + float(max(offsets)) + float(pad_days)
    return jd_min, jd_max, {
        "epoch": label,
        "reference_epoch_btjd": reference,
        "scan_time_offset_range_days": [float(min(offsets)), float(max(offsets))],
        "pad_days": float(pad_days),
    }


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_moving_followup_adapter_lineage(link_metrics_path, fits_metrics_epochs):
    """Bind moving-followup adapter inputs to the exact scan/FITS files used here."""
    link_metrics_path = Path(link_metrics_path)
    payload = json.loads(link_metrics_path.read_text())
    if payload.get("schema") != "astro-moving-followup-ztf-chain-adapter-v1":
        return {"schema": payload.get("schema"), "adapter_lineage_validated": False}
    inputs = payload.get("inputs") or {}
    target_scans = inputs.get("target_scan_sha256_by_epoch") or {}
    target_fits = inputs.get("target_fits_sha256_by_epoch") or {}
    expected_labels = set(target_scans)
    discovery_label = payload.get("discovery_epoch_label")
    if discovery_label is not None:
        expected_labels.add(str(discovery_label))
    actual_label_list = [str(label) for label, _, _ in fits_metrics_epochs]
    if len(actual_label_list) != len(set(actual_label_list)):
        raise ValueError("duplicate epoch labels would double-count observations in the archive ephemeris fit")
    actual_labels = set(actual_label_list)
    if discovery_label is not None and actual_labels != expected_labels:
        raise ValueError(
            "epoch labels do not match moving-followup chain adapter: "
            f"expected={sorted(expected_labels)} actual={sorted(actual_labels)}"
        )
    rows = {}
    for label, fits_path, metrics_path in fits_metrics_epochs:
        scan_hash = sha256_file(metrics_path)
        fits_hash = sha256_file(fits_path)
        if label in target_scans:
            expected_scan = target_scans[label]
            expected_fits = target_fits.get(label)
            role = "target"
        else:
            if discovery_label is not None and str(label) != str(discovery_label):
                raise ValueError(f"{label} is not the adapter discovery epoch")
            expected_scan = inputs.get("discovery_scan_sha256")
            expected_fits = inputs.get("discovery_fits_sha256")
            role = "discovery"
        if scan_hash != expected_scan:
            raise ValueError(f"{label} scan metrics hash does not match moving-followup chain adapter")
        if fits_hash != expected_fits:
            raise ValueError(f"{label} FITS hash does not match moving-followup chain adapter")
        rows[label] = {"role": role, "scan_metrics_sha256": scan_hash, "fits_sha256": fits_hash}
    return {
        "schema": payload["schema"],
        "adapter_lineage_validated": True,
        "link_metrics_sha256": sha256_file(link_metrics_path),
        "epochs": rows,
    }


def resolve_manual_jd_window(jd_min, jd_max):
    """Fill legacy single-bound windows with their historical default counterpart."""
    default_min, default_max = 2458790.0, 2458825.0
    if jd_min is None:
        jd_min = default_min
    if jd_max is None:
        jd_max = default_max
    return float(jd_min), float(jd_max)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--link-metrics", type=Path, default=Path("link-metrics.json"))
    parser.add_argument("--physical-chain-rank", type=int, default=1)
    parser.add_argument("--window-epoch-label", default=None)
    parser.add_argument("--window-pad-days", type=float, default=2.0)
    parser.add_argument("--epoch", nargs=3, action="append", required=True,
                        metavar=("LABEL", "FITS", "METRICS"))
    parser.add_argument("--out", type=Path, default=Path("ztf-validation-results"))
    parser.add_argument("--cache", type=Path, default=Path("ztf-cache"))
    parser.add_argument("--filtercode", default="zr")
    parser.add_argument("--product", default="scimrefdiffimg.fits.fz",
                        choices=["sciimg.fits", "scimrefdiffimg.fits.fz"])
    parser.add_argument("--jd-min", type=float, default=None)
    parser.add_argument("--jd-max", type=float, default=None)
    parser.add_argument("--group-days", type=float, default=14.0)
    parser.add_argument("--size-arcsec", type=int, default=240)
    parser.add_argument("--metadata-size-deg", type=float, default=2.2)
    parser.add_argument("--max-exposures-per-group", type=int, default=45)
    parser.add_argument("--min-exposures-per-group", type=int, default=3)
    parser.add_argument("--max-seeing", type=float, default=2.5)
    parser.add_argument("--min-maglimit", type=float, default=20.0)
    parser.add_argument("--metadata-cache", type=Path, default=Path("ztf-metadata-cache.csv"))
    args = parser.parse_args()

    fits_metrics_epochs = [(label, fits_path, metrics_path) for label, fits_path, metrics_path in args.epoch]
    adapter_lineage = validate_moving_followup_adapter_lineage(args.link_metrics, fits_metrics_epochs)
    ephemeris = load_quadratic_ephemeris(
        args.link_metrics,
        fits_metrics_epochs,
        physical_chain_rank=args.physical_chain_rank,
    )
    window_metadata = None
    if args.window_epoch_label is not None:
        if args.jd_min is not None or args.jd_max is not None:
            raise ValueError("--jd-min/--jd-max cannot be combined with --window-epoch-label")
        args.jd_min, args.jd_max, window_metadata = automatic_jd_window(
            fits_metrics_epochs, args.window_epoch_label, pad_days=args.window_pad_days,
        )
    else:
        args.jd_min, args.jd_max = resolve_manual_jd_window(args.jd_min, args.jd_max)
    center_jd = 0.5 * (args.jd_min + args.jd_max)
    center_ra, center_dec = predict_position(ephemeris, center_jd)
    rows = query_ztf_metadata_tap(
        center_ra, center_dec, args.metadata_size_deg, args.jd_min, args.jd_max, args.metadata_cache
    )
    selected = select_rows(
        rows, args.filtercode, args.jd_min, args.jd_max,
        max_seeing=args.max_seeing, min_maglimit=args.min_maglimit,
    )
    for row in selected:
        row["jd_tdb"] = ztf_obsjd_to_tdb(row["obsjd"])
        row["ra_pred"], row["dec_pred"] = predict_position(ephemeris, row["jd_tdb"])
    in_footprint = [
        row for row in selected
        if footprint_contains(row, row["ra_pred"], row["dec_pred"])
    ]
    in_footprint.sort(key=lambda row: row["obsjd"])

    groups = {}
    for row in in_footprint:
        group_index = int((row["obsjd"] - args.jd_min) // args.group_days)
        groups.setdefault(group_index, []).append(row)

    args.out.mkdir(parents=True, exist_ok=True)
    result_groups = {}
    npz_outputs = {}
    for group_index, group_rows in sorted(groups.items()):
        # Prefer the deepest, best-seeing exposures when a group is large.
        group_rows = sorted(group_rows, key=lambda row: (row["seeing"], -row["maglimit"]))
        group_rows = group_rows[:args.max_exposures_per_group]
        print(f"group {group_index}: downloading/processing {len(group_rows)} exposures", flush=True)
        processed = process_group(
            group_rows, ephemeris, args.cache, args.size_arcsec,
            product=args.product, min_exposures=args.min_exposures_per_group,
        )
        if "stacked" in processed:
            npz_outputs[f"group_{group_index}"] = processed.pop("stacked")
        if "cube" in processed:
            npz_outputs[f"group_{group_index}_cube"] = processed.pop("cube")
            npz_outputs[f"group_{group_index}_obsjd"] = processed.pop("obsjd")
            if "jd_tdb" in processed:
                npz_outputs[f"group_{group_index}_jd_tdb"] = processed.pop("jd_tdb")
        result_groups[str(group_index)] = processed
        if processed.get("scores"):
            print(
                f"group {group_index}: n={processed['exposure_count']} "
                f"center_z={processed['scores']['center_z']:.2f} "
                f"peak_z={processed['scores']['peak']['z']:.2f} "
                f"peak=({processed['scores']['peak']['x']:.0f},{processed['scores']['peak']['y']:.0f})",
                flush=True,
            )

    result = {
        "mode": "independent ZTF validation of frozen blind TESS chain; no published-track positions used for measurement",
        "chain_adapter_lineage": adapter_lineage,
        "time_scales": {"obsjd": "UTC", "ephemeris_jd": "TDB"},
        "filtercode": args.filtercode,
        "physical_chain_rank": int(args.physical_chain_rank),
        "jd_range": [args.jd_min, args.jd_max],
        **({"automatic_window": window_metadata} if window_metadata is not None else {}),
        "quality_cuts": {"max_seeing": args.max_seeing, "min_maglimit": args.min_maglimit},
        "group_days": args.group_days,
        "min_exposures_per_group": int(args.min_exposures_per_group),
        "metadata_rows": len(rows),
        "quality_selected_rows": len(selected),
        "predicted_positions_in_footprints": len(in_footprint),
        "quadratic_ephemeris": {
            "ra_ref": ephemeris["ra_ref"],
            "dec_ref": ephemeris["dec_ref"],
            "reference_epoch_btjd": ephemeris["reference_epoch_btjd"],
            "coefficients": [float(x) for x in ephemeris["coefficients"]],
            "chi2": ephemeris["chi2"],
            "dof": ephemeris["dof"],
            "distance_au": ephemeris["distance_au"],
        },
        "groups": result_groups,
        "caveats": [
            "Public science-minus-reference difference images are used when available; exposures without usable difference products are skipped.",
            "The ephemeris extrapolation error grows away from TESS Sector 19, so center_z is diagnostic; the peak within the search aperture is the validation statistic.",
            "Aperture-grid MAD is an empirical spatial-noise diagnostic, not a calibrated false-alarm probability.",
        ],
    }
    (args.out / "ztf-validation-metrics.json").write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    if npz_outputs:
        np.savez_compressed(args.out / "ztf-stacks.npz", **npz_outputs)
    print(json.dumps({
        "groups": {
            key: None if not value.get("scores") else {
                "exposures": value["exposure_count"],
                "center_z": value["scores"]["center_z"],
                "peak": value["scores"]["peak"],
            }
            for key, value in result_groups.items()
        }
    }, indent=2))


if __name__ == "__main__":
    main()
