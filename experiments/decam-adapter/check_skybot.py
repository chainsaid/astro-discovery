"""Check candidate positions against IMCCE SkyBoT: known asteroids at the
position+epoch. A detection matching a known object is a positive control;
one matching nothing is a discovery lead."""
import json
import urllib.request
import urllib.parse


def skybot_cone(ra_deg, dec_deg, jd, radius_arcsec=30):
    """Query SkyBoT for solar system objects in cone at epoch. Returns list of
    dicts with name, magnitude, position, or None on failure."""
    params = urllib.parse.urlencode({
        "-ep": jd, "-ra": ra_deg, "-dec": dec_deg,
        "-rd": radius_arcsec / 3600.0, "-output": "basic", "-mime": "json",
    })
    url = f"https://ssp.imcce.fr/webservices/skybot/api/conesearch.php?{params}"
    try:
        with urllib.request.urlopen(url, timeout=30) as resp:
            raw = resp.read()
    except Exception:
        return None
    # 204/empty body is a valid no-objects response, not a failure.
    if not raw or not raw.strip():
        return []
    try:
        return json.loads(raw)
    except Exception:
        return None


def format_matches(data):
    """SkyBoT json is a bare list of object dicts (keys: Name, RA (hms),
    DEC (dms), Class, VMag (mag), d (arcsec), dRA, dDEC ...)."""
    if not isinstance(data, list):
        return []
    return data


if __name__ == "__main__":
    # smoke test: dense-night epoch 2012-10-20 05:00 UTC, field center (30, 0)
    from astropy.time import Time
    jd = Time("2012-10-20T05:00:00", format="isot").jd
    data = skybot_cone(30.0, 0.0, jd, 60)
    matches = format_matches(data)
    print(f"skybot smoke test: {len(matches)} known objects within 60as of (30,0)")
    for m in matches[:5]:
        print(" ", m)
