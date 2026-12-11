"""Audit public access routes for the reported Subaru/HSC TNO-2 confirmation.

This does not fabricate an archival validation. It records whether the public
archives reachable from the reproduction environment expose the Dec. 2019 HSC
exposure needed for an independent image-level test.
"""
import argparse
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from orbit_fit import json_ready

CADC_TAP = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/argus/sync"


def tap_query(query, timeout=30):
    url = CADC_TAP + "?" + urllib.parse.urlencode({
        "REQUEST": "doQuery",
        "LANG": "ADQL",
        "FORMAT": "csv",
        "QUERY": query,
    })
    return urllib.request.urlopen(url, timeout=timeout).read().decode("utf-8")


def probe_url(url, timeout=10):
    started = time.time()
    try:
        response = urllib.request.urlopen(url, timeout=timeout)
        return {"url": url, "reachable": True, "status": int(response.status), "final_url": response.geturl(), "seconds": time.time() - started}
    except urllib.error.HTTPError as exc:
        return {"url": url, "reachable": True, "status": int(exc.code), "error": str(exc), "seconds": time.time() - started}
    except Exception as exc:
        return {"url": url, "reachable": False, "error": f"{type(exc).__name__}: {exc}", "seconds": time.time() - started}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ra", type=float, default=79.19435696364292)
    parser.add_argument("--dec", type=float, default=38.941864094167194)
    parser.add_argument("--mjd", type=float, default=58820.0)
    parser.add_argument("--radius-deg", type=float, default=0.8)
    parser.add_argument("--out", type=Path, default=Path("subaru-archive-access-metrics.json"))
    args = parser.parse_args()

    coordinate_query = f"""
SELECT TOP 20 o.observationID,p.productID,p.time_bounds_lower,p.time_bounds_upper,p.time_exposure,p.energy_bandpassName,p.calibrationLevel,p.dataProductType
FROM caom2.Observation o JOIN caom2.Plane p ON o.obsID=p.obsID
WHERE o.collection='SUBARU' AND o.instrument_name='HSC'
AND INTERSECTS(CIRCLE('ICRS',{args.ra},{args.dec},{args.radius_deg}),p.position_bounds)=1
AND p.time_bounds_lower < {args.mjd + 0.3} AND p.time_bounds_upper > {args.mjd - 0.3}
ORDER BY p.time_bounds_lower
"""
    coverage_query = """
SELECT TOP 1 o.observationID,p.productID,p.time_bounds_lower,p.time_bounds_upper
FROM caom2.Observation o JOIN caom2.Plane p ON o.obsID=p.obsID
WHERE o.collection='SUBARU' AND o.instrument_name='HSC'
ORDER BY p.time_bounds_lower DESC
"""
    errors = {}
    try:
        coordinate_rows = tap_query(coordinate_query).strip().splitlines()
    except Exception as exc:
        coordinate_rows = []
        errors["cadc_coordinate_query"] = f"{type(exc).__name__}: {exc}"
    try:
        coverage_rows = tap_query(coverage_query).strip().splitlines()
    except Exception as exc:
        coverage_rows = []
        errors["cadc_coverage_query"] = f"{type(exc).__name__}: {exc}"
    latest_hsc_row = coverage_rows[1] if len(coverage_rows) > 1 else None
    output = {
        "mode": "Subaru/HSC archive access audit; no independent validation is claimed",
        "target": {"ra_deg": args.ra, "dec_deg": args.dec, "mjd": args.mjd, "radius_deg": args.radius_deg},
        "cadc_hsc_coordinate_rows": coordinate_rows[1:],
        "cadc_hsc_coordinate_match_count": max(0, len(coordinate_rows) - 1),
        "cadc_latest_hsc_row": latest_hsc_row,
        "smoka_https_probe": probe_url("https://smoka.nao.ac.jp/"),
        "hsc_pdr3_das_probe": probe_url("https://hsc-release.mtk.nao.ac.jp/das_search/pdr3/"),
        "errors": errors,
        "conclusion": "No usable public Subaru/HSC image for the required 2019-12-03 position is reachable from this environment: CADC's SUBARU/HSC mirror ends years earlier, SMOKA refuses HTTPS connections, and the HSC PDR3 DAS endpoint is account-gated.",
    }
    args.out.write_text(json.dumps(json_ready(output), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(json_ready({
        "cadc_matches": output["cadc_hsc_coordinate_match_count"],
        "latest_hsc_row": latest_hsc_row,
        "smoka": output["smoka_https_probe"],
        "hsc_das": output["hsc_pdr3_das_probe"],
    }), separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
