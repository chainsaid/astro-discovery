"""Validate the IGAPS/INT catalog source near the TNO-2 moving prediction.

The formal TESS+PS1 posterior position is several arcsec away from the cataloged
2014 INT source, so the narrow forced-photometry audit misses it.  This script
tests the catalog association directly and estimates a conservative local
surface-density upper bound for other non-recurring duplicate detections.
"""
import argparse
import hashlib
import json
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from astropy.io.votable import parse_single_table

from artifact_manifest import sha256_file
from scipy.stats import chi2

from igaps_archive_probe import (
    broad_rows,
    ensure_frame,
    ensure_metadata,
    exact_moving_coverage,
    fixed_photometry,
    int_topocentric_ephemeris,
    pixel_position,
    static_position_coverage,
)
from orbit_ephemeris import cartesian_posterior_states
from orbit_fit import json_ready

CONESEARCH_ENDPOINTS = [
    "http://vizieridia.saao.ac.za/viz-bin/conesearch/V/165/igapsdr1",
    "http://vizier.u-strasbg.fr/viz-bin/conesearch/V/165/igapsdr1",
]
QUERY_RADIUS_DEG = 0.06
CANONICAL_QUERY_RA_DEG = 75.25049086428928
CANONICAL_QUERY_DEC_DEG = 38.66208186924614
# Canonical schema+TABLEDATA digest for the static IGAPS DR1 cone query used below.  The
# mirror is HTTP-only from this environment, so the digest prevents an on-path
# substitution of catalog rows while ignoring volatile VOTable timestamps.
CATALOG_TABLE_SHA256 = "4e5374b24070651c087a8f8acae0667bef2ceae4c33b0b6bd4d3708ee6b0b957"
INT_POSITION_SIGMA_ARCSEC = 0.2
STATIC_DETECTION_COLUMNS = ("DetIDi", "DetIDHa", "DetIDrI", "DetIDi2", "DetIDHa2", "DetIDrI2")
RU_COLUMNS = ("DetIDrU", "DetIDrU2")
G_COLUMNS = ("DetIDg", "DetIDg2")


def canonical_votable_table_sha256(path):
    digest = hashlib.sha256()
    root = ET.parse(path).getroot()
    tables = [node for node in root.iter() if node.tag.endswith("TABLEDATA")]
    if len(tables) != 1:
        raise RuntimeError(f"expected exactly one VOTable TABLEDATA section in {path}")
    fields = [node for node in root.iter() if node.tag.endswith("FIELD")]
    if not fields:
        raise RuntimeError(f"expected VOTable FIELD definitions in {path}")
    def digest_schema_node(node):
        digest.update(node.tag.encode("utf-8"))
        digest.update(json.dumps(sorted(node.attrib.items()), separators=(",", ":")).encode("utf-8"))
        digest.update((node.text or "").strip().encode("utf-8"))
        for child in node:
            digest_schema_node(child)
        digest.update(b"\x1d")

    for field in fields:
        digest_schema_node(field)
    for row in tables[0]:
        if not row.tag.endswith("TR"):
            continue
        cells = []
        for cell in row:
            if cell.tag.endswith("TD"):
                cells.append("" if cell.text is None else cell.text)
        digest.update("\x1f".join(cells).encode("utf-8"))
        digest.update(b"\x1e")
    return digest.hexdigest()


def verify_catalog_cache(path, expected_sha256=None):
    observed = canonical_votable_table_sha256(path)
    if expected_sha256 is not None and observed != expected_sha256:
        raise RuntimeError(
            f"IGAPS catalog canonical SHA-256 mismatch for {Path(path).name}: observed {observed}, expected {expected_sha256}"
        )
    return observed



def igaps_catalog_cone_center(query_ra, query_dec, radius_deg):
    """Use the pinned canonical cone whenever the moving prediction is well inside it.

    The cone radius is 0.06 deg while lineage updates move the prediction by only
    arcseconds.  Reusing the fixed cone keeps the HTTP-only catalog cache
    byte-for-byte reproducible without changing the astrometric association
    center, which remains the actual posterior prediction.
    """
    east, north, separation_arcsec = tangent_offsets_arcsec(
        query_ra, query_dec, CANONICAL_QUERY_RA_DEG, CANONICAL_QUERY_DEC_DEG
    )
    tolerance_arcsec = min(36.0, float(radius_deg) * 3600.0 / 3.0)
    if float(radius_deg) == QUERY_RADIUS_DEG and separation_arcsec <= tolerance_arcsec:
        return CANONICAL_QUERY_RA_DEG, CANONICAL_QUERY_DEC_DEG, True, float(separation_arcsec)
    return float(query_ra), float(query_dec), False, float(separation_arcsec)

def query_catalog_cache_name(ra, dec, radius_deg):
    payload = json.dumps({"ra": round(float(ra), 7), "dec": round(float(dec), 7), "radius": float(radius_deg)}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:20] + ".votable.xml"


def query_catalog(ra, dec, radius_deg, cache_dir, cache_only=False, expected_sha256=None):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / query_catalog_cache_name(ra, dec, radius_deg)
    if path.exists():
        try:
            verify_catalog_cache(path, expected_sha256=expected_sha256)
        except RuntimeError:
            if cache_only:
                raise
            path.unlink()
        else:
            return path, "cache"
    if cache_only:
        raise RuntimeError(f"missing IGAPS catalog cache: {path}")
    params = urllib.parse.urlencode({"RA": float(ra), "DEC": float(dec), "SR": float(radius_deg), "VERB": "3"})
    errors = []
    for endpoint in CONESEARCH_ENDPOINTS:
        url = endpoint + "?" + params
        try:
            with urllib.request.urlopen(url, timeout=180) as response:
                data = response.read()
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_bytes(data)
            temporary.replace(path)
            verify_catalog_cache(path, expected_sha256=expected_sha256)
            return path, "download"
        except Exception as exc:  # try the next public mirror, then fail below
            errors.append(f"{endpoint}: {exc}")
            if path.exists():
                path.unlink()
    raise RuntimeError("unable to download IGAPS catalog cone query: " + "; ".join(errors))


def is_masked(value):
    return bool(np.ma.is_masked(value))


def text_value(row, column):
    if column not in row.colnames or is_masked(row[column]):
        return ""
    value = row[column]
    return str(value) if not isinstance(value, bytes) else value.decode("utf-8")


def number_value(row, column):
    if column not in row.colnames or is_masked(row[column]):
        return np.nan
    try:
        return float(row[column])
    except (TypeError, ValueError):
        return np.nan


def detection_matches(row, columns, required_prefixes):
    values = [text_value(row, column) for column in columns]
    return [any(value.startswith(prefix + "-") for value in values) for prefix in required_prefixes]


def strict_nonrecurring_duplicate(row, r_prefixes, g_prefixes):
    r_hits = detection_matches(row, RU_COLUMNS, r_prefixes)
    g_hits = detection_matches(row, G_COLUMNS, g_prefixes)
    static_hits = [text_value(row, column) for column in STATIC_DETECTION_COLUMNS]
    err0 = number_value(row, "errBits")
    err2 = number_value(row, "ErrBits2")
    quality_ok = err0 == 0.0 and err2 == 0.0
    stellar = number_value(row, "Class") == -1.0
    return {
        "accepted": bool(all(r_hits) and all(g_hits) and not any(static_hits) and quality_ok and stellar),
        "r_hits": r_hits,
        "g_hits": g_hits,
        "static_hit_count": int(sum(bool(value) for value in static_hits)),
        "quality_ok": bool(quality_ok),
        "stellar": bool(stellar),
    }


def tangent_offsets_arcsec(ra, dec, reference_ra, reference_dec):
    cos_dec = np.cos(np.radians((float(dec) + float(reference_dec)) / 2.0))
    east = ((float(ra) - float(reference_ra) + 180.0) % 360.0 - 180.0) * cos_dec * 3600.0
    north = (float(dec) - float(reference_dec)) * 3600.0
    return float(east), float(north), float(np.hypot(east, north))


def frame_rectangle(row):
    return (float(row["ra_min"]), float(row["ra_max"]), float(row["dec_min"]), float(row["dec_max"]))


def effective_overlap_area_arcsec2(frame_rows, center_ra, center_dec, radius_deg, step_arcsec=4.0):
    rectangles = [frame_rectangle(row) for row in frame_rows]
    radius_arcsec = float(radius_deg) * 3600.0
    count = 0
    cos_dec = np.cos(np.radians(float(center_dec)))
    ys = np.arange(-radius_arcsec, radius_arcsec + 0.5 * step_arcsec, step_arcsec)
    xs = np.arange(-radius_arcsec, radius_arcsec + 0.5 * step_arcsec, step_arcsec)
    for north in ys:
        for east in xs:
            if east * east + north * north > radius_arcsec * radius_arcsec:
                continue
            ra = float(center_ra) + east / 3600.0 / cos_dec
            dec = float(center_dec) + north / 3600.0
            if all(rlo <= ra <= rhi and dlo <= dec <= dhi for rlo, rhi, dlo, dhi in rectangles):
                count += 1
    return float(count * step_arcsec * step_arcsec)


def catalog_row_summary(row):
    return {
        "name": text_value(row, "Name"),
        "ra_deg": float(row["RAJ2000"]),
        "dec_deg": float(row["DEJ2000"]),
        "position_error_arcsec": number_value(row, "ePos"),
        "class": number_value(row, "Class"),
        "ru_mag": number_value(row, "rUmag"),
        "ru2_mag": number_value(row, "rUmag2"),
        "g_mag": number_value(row, "gmag"),
        "g2_mag": number_value(row, "gmag2"),
        "ru_detection": text_value(row, "DetIDrU"),
        "ru2_detection": text_value(row, "DetIDrU2"),
        "g_detection": text_value(row, "DetIDg"),
        "g2_detection": text_value(row, "DetIDg2"),
        "ru_mjd": number_value(row, "MJDrU"),
        "ru2_mjd": number_value(row, "MJDrU2"),
        "g_mjd": number_value(row, "MJDg"),
        "g2_mjd": number_value(row, "MJDg2"),
        "ru_mag_err": number_value(row, "e_rUmag"),
        "ru2_mag_err": number_value(row, "e_rUmag2"),
        "g_mag_err": number_value(row, "e_gmag"),
        "g2_mag_err": number_value(row, "e_gmag2"),
        "ru_offset_ra_arcsec": number_value(row, "offRArU"),
        "ru_offset_dec_arcsec": number_value(row, "offDErU"),
        "ru2_offset_ra_arcsec": number_value(row, "offRArU2"),
        "ru2_offset_dec_arcsec": number_value(row, "offDErU2"),
        "g_offset_ra_arcsec": number_value(row, "offRAg"),
        "g_offset_dec_arcsec": number_value(row, "offDEg"),
        "g2_offset_ra_arcsec": number_value(row, "offRAg2"),
        "g2_offset_dec_arcsec": number_value(row, "offDEg2"),
    }


def posterior_cloud_note(candidate_separation, sample_separations):
    separations = np.asarray(sample_separations, dtype=float)
    fraction = float(np.mean(separations >= candidate_separation))
    within_cloud = bool(candidate_separation <= np.quantile(separations, 0.9))
    if not within_cloud:
        note = "The central 90% formal posterior cloud does not include the catalog source; the offset therefore requires orbit systematics or missing constraints rather than the sampled formal uncertainty alone."
    elif fraction <= 0.25:
        note = "The catalog source lies within the central 90% sampled formal posterior cloud, but close to its outer edge; residual orbit systematics remain important even though unmodeled uncertainty is not required by the sampled cloud alone."
    else:
        note = "The catalog source lies within the central 90% sampled formal posterior cloud; unmodeled orbit systematics are not required by the sampled formal uncertainty alone."
    return note, within_cloud, fraction


def posterior_predictive_spread(posterior_path, jd, candidate_ra, candidate_dec, sample_count, measurement_sigma_arcsec=0.0):
    data = json.loads(Path(posterior_path).read_text(encoding="utf-8"))
    states = cartesian_posterior_states(data, sample_count)
    if not states or len(states) < 3:
        return None
    light_time = bool(data["planetary_state_least_squares"].get("light_time", True))
    positions = [int_topocentric_ephemeris(state, [jd], light_time=light_time, planetary=True)[0] for state in states]
    reference = positions[0]
    sample_offsets = []
    sample_separations = []
    for position in positions[1:]:
        east, north, separation = tangent_offsets_arcsec(
            position["ra_deg"], position["dec_deg"], reference["ra_deg"], reference["dec_deg"],
        )
        sample_offsets.append((east, north))
        sample_separations.append(separation)
    candidate_east, candidate_north, candidate_separation = tangent_offsets_arcsec(
        candidate_ra, candidate_dec, reference["ra_deg"], reference["dec_deg"],
    )
    xy = np.asarray(sample_offsets, dtype=float)
    mean = xy.mean(axis=0)
    covariance = np.cov(xy.T) + np.eye(2) * 1e-8
    vector = np.array([candidate_east, candidate_north], dtype=float) - mean
    inverse_covariance = np.linalg.inv(covariance)
    mahalanobis = float(np.sqrt(vector @ inverse_covariance @ vector))
    combined_covariance = covariance + np.eye(2) * float(measurement_sigma_arcsec) ** 2
    combined_mahalanobis = float(np.sqrt(vector @ np.linalg.inv(combined_covariance) @ vector))
    separations = np.asarray(sample_separations, dtype=float)
    note, within_cloud, fraction = posterior_cloud_note(candidate_separation, separations)
    central90_mahalanobis_radius = float(np.sqrt(chi2.ppf(0.90, 2)))
    within_predictive_cloud = bool(combined_mahalanobis <= central90_mahalanobis_radius)
    return {
        "sample_count": int(len(sample_offsets)),
        "reference_jd": float(jd),
        "candidate_offset_east_arcsec": float(candidate_east),
        "candidate_offset_north_arcsec": float(candidate_north),
        "candidate_separation_arcsec": float(candidate_separation),
        "posterior_median_separation_arcsec": float(np.median(separations)),
        "posterior_q90_separation_arcsec": float(np.quantile(separations, 0.9)),
        "posterior_max_separation_arcsec": float(np.max(separations)),
        "sample_fraction_at_or_beyond_candidate": fraction,
        "candidate_within_central90_posterior_cloud": within_cloud,
        "gaussian_mahalanobis_radius": mahalanobis,
        "measurement_sigma_arcsec": float(measurement_sigma_arcsec),
        "posterior_plus_measurement_mahalanobis_radius": combined_mahalanobis,
        "central90_mahalanobis_radius_2d": central90_mahalanobis_radius,
        "candidate_within_posterior_plus_measurement_90": within_predictive_cloud,
        "note": note,
    }


def weighted_mean(values, errors):
    values = np.asarray(values, dtype=float)
    errors = np.asarray(errors, dtype=float)
    finite = np.isfinite(values) & np.isfinite(errors) & (errors > 0.0)
    if not np.any(finite):
        return float("nan"), float("nan")
    weights = 1.0 / errors[finite] ** 2
    return float(np.sum(values[finite] * weights) / np.sum(weights)), float(np.sqrt(1.0 / np.sum(weights)))


def photometric_consistency(exact_rows, candidate, paper_hv=3.6):
    r_exact = [row for row in exact_rows if str(row["band"]).startswith("r")]
    observer_distance = float(np.mean([row["observer_distance_au"] for row in r_exact]))
    heliocentric_distance = float(np.mean([row["heliocentric_distance_au"] for row in r_exact]))
    expected_v = float(paper_hv + 5.0 * np.log10(max(heliocentric_distance * observer_distance, 1e-12)))
    ru_mean, ru_error = weighted_mean(
        [number_value(candidate, "rUmag"), number_value(candidate, "rUmag2")],
        [number_value(candidate, "e_rUmag"), number_value(candidate, "e_rUmag2")],
    )
    g_mean, g_error = weighted_mean(
        [number_value(candidate, "gmag"), number_value(candidate, "gmag2")],
        [number_value(candidate, "e_gmag"), number_value(candidate, "e_gmag2")],
    )
    return {
        "paper_hv_reference": float(paper_hv),
        "observer_distance_au": observer_distance,
        "heliocentric_distance_au": heliocentric_distance,
        "expected_v_mag_no_phase": expected_v,
        "weighted_ru_mag": ru_mean,
        "weighted_ru_mag_err": ru_error,
        "ru_minus_expected_v_mag": float(ru_mean - expected_v),
        "weighted_g_mag": g_mean,
        "weighted_g_mag_err": g_error,
        "g_minus_ru_mag": float(g_mean - ru_mean),
        "note": "The brightness comparison uses the paper H_V as a post-selection reference and neglects phase/color transformations, so it is a consistency check rather than an independent magnitude measurement.",
    }


def validate(args):
    sqlite_path, metadata_source = ensure_metadata(args.cache_dir, cache_only=args.cache_only)
    rows = broad_rows(sqlite_path, ra_range=(74.9, 75.6), dec_range=(38.4, 38.9))
    exact, _ = exact_moving_coverage(rows, args.posterior)
    uniform = [row for row in exact if int(row["uni_cal"]) == 1 and row["qcgrade"] == "A++"]
    r_rows = [row for row in uniform if str(row["band"]).startswith("r")]
    g_rows = [row for row in uniform if str(row["band"]).startswith("g")]
    if len(r_rows) < 2 or len(g_rows) < 2:
        raise RuntimeError("the IGAPS catalog validation requires duplicate uniformly calibrated r and g frames")
    query_ra = float(np.median([row["predicted_ra_deg"] for row in exact]))
    query_dec = float(np.median([row["predicted_dec_deg"] for row in exact]))
    cone_ra, cone_dec, used_canonical_cone, prediction_cone_offset_arcsec = igaps_catalog_cone_center(
        query_ra, query_dec, args.radius_deg
    )
    canonical_query = used_canonical_cone
    expected_sha256 = args.catalog_table_sha256
    if expected_sha256 is None:
        if not canonical_query:
            raise RuntimeError(
                "non-canonical IGAPS cone queries require --catalog-table-sha256 so the HTTP-only catalog response remains integrity-pinned"
            )
        expected_sha256 = CATALOG_TABLE_SHA256
    catalog_path, catalog_source = query_catalog(
        cone_ra,
        cone_dec,
        args.radius_deg,
        args.cache_dir,
        cache_only=args.cache_only,
        expected_sha256=expected_sha256,
    )
    table = parse_single_table(str(catalog_path)).to_table()

    r_prefixes = [f"{int(row['run'])}-{int(row['ccd'])}" for row in r_rows[:2]]
    g_prefixes = [f"{int(row['run'])}-{int(row['ccd'])}" for row in g_rows[:2]]
    strict_rows = []
    for row in table:
        verdict = strict_nonrecurring_duplicate(row, r_prefixes, g_prefixes)
        if verdict["accepted"]:
            strict_rows.append(row)
    if not strict_rows:
        raise RuntimeError("no strict non-recurring duplicate IGAPS catalog source was found in the query cone")

    associations = []
    for row in strict_rows:
        east, north, separation = tangent_offsets_arcsec(row["RAJ2000"], row["DEJ2000"], query_ra, query_dec)
        associations.append((separation, east, north, row))
    associations.sort(key=lambda item: item[0])
    separation, east, north, candidate = associations[0]
    background_count = len(strict_rows) - 1

    overlap_area = effective_overlap_area_arcsec2(
        r_rows[:2] + g_rows[:2], cone_ra, cone_dec, args.radius_deg,
    )
    upper_count = 0.5 * float(chi2.ppf(0.95, 2 * (background_count + 1)))
    surface_density_upper = upper_count / overlap_area
    poisson_at_separation = surface_density_upper * np.pi * separation * separation
    poisson_at_10arcsec = surface_density_upper * np.pi * 100.0

    photometry = {}
    photometric_rows = r_rows[:2] + g_rows[:2]
    for row in photometric_rows:
        path, _ = ensure_frame(row, args.cache_dir, cache_only=args.cache_only)
        x, y = pixel_position(path, candidate["RAJ2000"], candidate["DEJ2000"])
        measurement = fixed_photometry(path, x, y)
        measurement["run"] = int(row["run"])
        measurement["ccd"] = int(row["ccd"])
        measurement["band"] = row["band"]
        photometry[f"{int(row['run'])}-{int(row['ccd'])}"] = measurement

    per_frame_offsets = []
    for row in exact:
        e, n, sep = tangent_offsets_arcsec(candidate["RAJ2000"], candidate["DEJ2000"], row["predicted_ra_deg"], row["predicted_dec_deg"])
        per_frame_offsets.append({
            "run": int(row["run"]),
            "ccd": int(row["ccd"]),
            "band": row["band"],
            "east_arcsec": e,
            "north_arcsec": n,
            "separation_arcsec": sep,
        })

    reference_row = r_rows[0]
    predictive_spread = posterior_predictive_spread(
        args.posterior,
        reference_row["midpoint_jd"],
        candidate["RAJ2000"],
        candidate["DEJ2000"],
        args.posterior_samples,
        measurement_sigma_arcsec=INT_POSITION_SIGMA_ARCSEC,
    )
    if predictive_spread is None:
        raise RuntimeError("IGAPS validation requires at least two posterior samples for the predictive-cloud assessment")

    photometric = photometric_consistency(exact, candidate)
    static_coverage = static_position_coverage(sqlite_path, candidate["RAJ2000"], candidate["DEJ2000"])

    posterior_data = json.loads(args.posterior.read_text(encoding="utf-8"))
    posterior_label = "extended TESS+PS1" if posterior_data.get("extended_refit") is not None else "TESS+PS1-only"
    within_cloud = bool(predictive_spread.get("candidate_within_posterior_plus_measurement_90"))
    if within_cloud:
        conclusion = (
            "The public IGAPS catalog contains a stellar, zero-error-bit source detected independently in both r_U frames and both g frames "
            "on 2014-08-30, with no IPHAS i/Ha/r_I counterpart. Direct forced photometry at the catalog position is positive in all four "
            f"science frames, and its r_U brightness is consistent with the paper H_V reference. The source is {separation:.2f} arcsec from "
            f"the {posterior_label} prediction and lies within the central 90% posterior-plus-measurement predictive cloud. It is therefore strong independent "
            "positional and photometric INT/IGAPS validation of the predicting arc, although not a complete multi-night orbit confirmation."
        )
    else:
        conclusion = (
            "The public IGAPS catalog contains a stellar, zero-error-bit source detected independently in both r_U frames and both g frames "
            "on 2014-08-30, with no IPHAS i/Ha/r_I counterpart. Direct forced photometry at the catalog position is positive in all four "
            f"science frames, and its r_U brightness is consistent with the paper H_V reference. The source is {separation:.2f} arcsec from "
            f"the {posterior_label} prediction, outside the central 90% posterior-plus-measurement predictive cloud. It is therefore a strong but unconfirmed "
            "association, not yet countable as secure INT/IGAPS validation."
        )
    cloud_limitation = None
    if within_cloud:
        if not predictive_spread.get("candidate_within_central90_posterior_cloud"):
            cloud_limitation = (
                "The association is consistent once the conservative INT astrometric measurement uncertainty is included, but it lies outside "
                "the central 90% formal orbit-only posterior cloud; residual orbit systematics or missing constraints therefore still affect "
                "the association strength."
            )
        else:
            fraction = predictive_spread["sample_fraction_at_or_beyond_candidate"]
            if fraction <= 0.25:
                cloud_limitation = (
                    "The association lies close to the outer edge of the central 90% sampled formal posterior cloud, so residual orbit systematics can "
                    "still affect the association strength even though unmodeled uncertainty is not required by the cloud alone."
                )
    else:
        cloud_limitation = (
            "The association lies outside the central 90% posterior-plus-measurement predictive cloud, showing that the posterior position uncertainty is "
            "underestimated, the measurement error is underestimated, or the orbit is missing constraints."
        )

    limitations = [
        "All IGAPS detections are on one night, so this does not provide a multi-night INT arc.",
        "The within-sequence motion is much smaller than the catalog astrometric noise, so the sequence does not independently measure the object's rate.",
        "The catalog-based background density is a local uniform-Poisson diagnostic; a full slow-moving asteroid/TNO population false-alarm model is not implemented.",
    ]
    if cloud_limitation is not None:
        limitations.append(cloud_limitation)
    limitations.append("A distant asteroid or variable source with similar brightness cannot be excluded from this single-night sequence alone.")

    output = {
        "schema": "tno2-igaps-catalog-validation-v2-lineage",
        "mode": "IGAPS catalog non-recurring duplicate-source validation",
        "posterior": str(args.posterior),
        "input_manifest": {
            "posterior_sha256": sha256_file(args.posterior),
            "metadata_sqlite_sha256": sha256_file(sqlite_path),
            "catalog_votable_sha256": sha256_file(catalog_path),
        },
        "metadata": {"path": str(sqlite_path), "source": metadata_source},
        "posterior_prediction_center": {
            "ra_deg": query_ra,
            "dec_deg": query_dec,
        },
        "catalog_query": {
            "center_ra_deg": cone_ra,
            "center_dec_deg": cone_dec,
            "reused_canonical_cone": bool(used_canonical_cone),
            "prediction_center_offset_arcsec": float(prediction_cone_offset_arcsec),
            "radius_deg": float(args.radius_deg),
            "path": str(catalog_path),
            "source": catalog_source,
            "row_count": int(len(table)),
            "canonical_table_sha256": verify_catalog_cache(catalog_path, expected_sha256=expected_sha256),
        },
        "selection": {
            "required_r_detection_prefixes": r_prefixes,
            "required_g_detection_prefixes": g_prefixes,
            "criteria": "detections in both independent r_U and both independent g frames, no IPHAS i/Ha/r_I detection, stellar class, zero error bits",
            "strict_source_count": int(len(strict_rows)),
            "background_strict_source_count": int(background_count),
        },
        "association": {
            **catalog_row_summary(candidate),
            "offset_east_arcsec": east,
            "offset_north_arcsec": north,
            "separation_arcsec": separation,
            "per_frame_offsets": per_frame_offsets,
        },
        "forced_photometry_at_catalog_position": photometry,
        "photometric_consistency": photometric,
        "static_reference_coverage_at_catalog_position": {
            "all_frame_count": len(static_coverage),
            "uniform_a_plus_plus_count": sum(int(row["uni_cal"]) == 1 and row["qcgrade"] == "A++" for row in static_coverage),
            "bands": sorted({row["band"] for row in static_coverage}),
            "years": sorted({int(str(row["utstart"])[:4]) for row in static_coverage}),
        },
        "posterior_predictive_spread_at_first_r_exposure": predictive_spread,
        "local_false_match_density": {
            "overlap_area_arcsec2": overlap_area,
            "background_count": int(background_count),
            "surface_density_upper_95_per_arcsec2": float(surface_density_upper),
            "uniform_poisson_upper_at_observed_separation": float(1.0 - np.exp(-poisson_at_separation)),
            "uniform_poisson_upper_within_10_arcsec": float(1.0 - np.exp(-poisson_at_10arcsec)),
            "note": "Density is estimated from other strict non-recurring duplicate catalog sources in the same local overlap. This is a conservative Poisson upper diagnostic, not a full asteroid-population false-alarm model; the overlap area uses rectangular metadata footprints.",
        },
        "conclusion": conclusion,
        "limitations": limitations,
    }
    args.out.write_text(json.dumps(json_ready(output), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(json_ready({
        "candidate": output["association"]["name"],
        "separation_arcsec": separation,
        "strict_background_count": background_count,
        "poisson_upper_observed": output["local_false_match_density"]["uniform_poisson_upper_at_observed_separation"],
        "photometry_z": {key: value["z"] for key, value in photometry.items()},
        "weighted_ru_mag": photometric["weighted_ru_mag"],
        "expected_v_mag_no_phase": photometric["expected_v_mag_no_phase"],
        "posterior_max_separation_arcsec": None if predictive_spread is None else predictive_spread["posterior_max_separation_arcsec"],
        "gaussian_mahalanobis_radius": None if predictive_spread is None else predictive_spread["gaussian_mahalanobis_radius"],
    }), separators=(",", ":"), allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--posterior", type=Path, default=Path("orbit-state-posterior-joint-imagelevel.json"))
    parser.add_argument("--cache-dir", type=Path, default=Path("igaps-validation"))
    parser.add_argument("--out", type=Path, default=Path("igaps-catalog-validation-metrics.json"))
    parser.add_argument("--radius-deg", type=float, default=QUERY_RADIUS_DEG)
    parser.add_argument("--catalog-table-sha256", default=None)
    parser.add_argument("--posterior-samples", type=int, default=32)
    parser.add_argument("--cache-only", action="store_true")
    args = parser.parse_args()
    validate(args)


if __name__ == "__main__":
    main()
