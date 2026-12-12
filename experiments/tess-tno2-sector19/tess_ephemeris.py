"""JPL Horizons ephemerides for the TESS spacecraft."""
import hashlib
import json
import os
import re
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicHermiteSpline

from orbit_fit import ECLIPTIC_TO_EQUATORIAL

HORIZONS_API = "https://ssd.jpl.nasa.gov/api/horizons.api"
VECTOR_FLOAT_RE = re.compile(r"[-+]?\d+\.\d+E[-+]\d+")


def parse_vector_table(text):
    start = text.find("$$SOE")
    end = text.find("$$EOE")
    if start < 0 or end < 0:
        raise ValueError("Horizons response lacks a vector table")
    table = text[start:end]
    rows = []
    blocks = re.split(r"\n(?=\d+\.\d+ = )", table)
    for block in blocks:
        jd_match = re.search(r"(\d+\.\d+) = ", block)
        if not jd_match:
            continue
        values = [float(x) for x in VECTOR_FLOAT_RE.findall(block)]
        if len(values) != 6:
            raise ValueError(f"Horizons vector row has {len(values)} numeric values")
        rows.append({
            "jd": float(jd_match.group(1)),
            "position_ecliptic_au": values[:3],
            "velocity_ecliptic_au_day": values[3:],
        })
    if len(rows) < 2:
        raise ValueError("Horizons vector table has fewer than two rows")
    return rows


def query_horizons_vectors(start_jd, end_jd, step_hours=3.0):
    step_minutes = max(1, int(round(float(step_hours) * 60.0)))
    params = {
        "format": "text",
        "COMMAND": "'-95'",
        "MAKE_EPHEM": "'YES'",
        "EPHEM_TYPE": "'VECTORS'",
        "CENTER": "'@sun'",
        "START_TIME": f"'JD{float(start_jd):.7f}'",
        "STOP_TIME": f"'JD{float(end_jd):.7f}'",
        "STEP_SIZE": f"'{step_minutes}m'",
        "OUT_UNITS": "'AU-D'",
        "REF_PLANE": "'ECLIPTIC'",
        "REF_SYSTEM": "'J2000'",
        "VEC_TABLE": "'2'",
        "TIME_TYPE": "'TDB'",
    }
    url = HORIZONS_API + "?" + urllib.parse.urlencode(params)
    text = urllib.request.urlopen(url, timeout=180).read().decode("utf-8")
    return parse_vector_table(text)

def rows_cover_window(rows, start_jd, end_jd, tolerance_days=1e-7):
    if not rows:
        return False
    jd = [float(row["jd"]) for row in rows]
    return min(jd) <= float(start_jd) + tolerance_days and max(jd) >= float(end_jd) - tolerance_days



def cache_key(start_jd, end_jd, step_hours):
    payload = json.dumps({
        "start": round(float(start_jd), 7),
        "end": round(float(end_jd), 7),
        "step_hours": float(step_hours),
        "target": "-95",
        "center": "@sun",
        "frame": "ecliptic-J2000",
    }, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:20] + ".json"


class EphemerisSegment:
    def __init__(self, rows):
        rows = sorted(rows, key=lambda row: row["jd"])
        self.jd = np.array([row["jd"] for row in rows], dtype=float)
        self.positions = np.array([row["position_ecliptic_au"] for row in rows], dtype=float)
        self.velocities = np.array([row["velocity_ecliptic_au_day"] for row in rows], dtype=float)
        self.position_spline = CubicHermiteSpline(self.jd, self.positions, self.velocities, axis=0)

    def contains(self, jd):
        return self.jd[0] - 1e-9 <= float(jd) <= self.jd[-1] + 1e-9

    def state(self, jd):
        jd = float(jd)
        if not self.contains(jd):
            raise ValueError("TESS ephemeris segment evaluated outside its span")
        return self.position_spline(jd), self.position_spline(jd, nu=1)


class TessEphemeris:
    def __init__(self, segments):
        self.segments = list(segments)
        if not self.segments:
            raise ValueError("at least one ephemeris segment is required")

    @classmethod
    def load(cls, start_jd, end_jd, cache_dir="tess-ephemeris-cache", step_hours=3.0, cache_only=False):
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        path = cache_dir / cache_key(start_jd, end_jd, step_hours)
        rows = None
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            cached_rows = data["rows"]
            # Cache-only mode must remain backward compatible with older tables
            # that stop inside caller-added padding but still cover the frames a
            # scan evaluates. When downloads are allowed, however, a table short
            # of the requested window is refreshed instead of failing forever.
            if rows_cover_window(cached_rows, start_jd, end_jd) or cache_only:
                rows = cached_rows
        elif cache_only:
            raise FileNotFoundError(path)
        if rows is None:
            # Horizons may omit the exact stop time and, for some unaligned
            # windows, one additional sampled step. Query two extra steps so
            # the tabulated segment covers the requested end despite that
            # endpoint behavior.
            padding_days = 2.0 * float(step_hours) / 24.0
            query_start_jd = float(start_jd) - padding_days
            query_end_jd = float(end_jd) + padding_days
            rows = query_horizons_vectors(query_start_jd, query_end_jd, step_hours=step_hours)
            payload = json.dumps({
                "target": "TESS/-95",
                "center": "@sun",
                "frame": "ecliptic-J2000",
                "units": "au, au/day",
                "time_scale": "TDB",
                "step_hours": float(step_hours),
                "rows": rows,
            }, separators=(",", ":")) + "\n"
            descriptor, temporary_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
            try:
                with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                    handle.write(payload)
                os.replace(temporary_name, path)
            except Exception:
                Path(temporary_name).unlink(missing_ok=True)
                raise
            time.sleep(0.2)
        return cls([EphemerisSegment(rows)])

    @classmethod
    def load_windows(cls, windows, cache_dir="tess-ephemeris-cache", step_hours=3.0, cache_only=False):
        segments = []
        for start_jd, end_jd in windows:
            segments.extend(cls.load(
                start_jd, end_jd,
                cache_dir=cache_dir,
                step_hours=step_hours,
                cache_only=cache_only,
            ).segments)
        return cls(segments)

    def state_ecliptic(self, jd):
        for segment in self.segments:
            if segment.contains(jd):
                return segment.state(jd)
        raise ValueError(f"no TESS ephemeris segment covers JD {float(jd):.7f}")

    def position_ecliptic(self, jd):
        return self.state_ecliptic(jd)[0]

    def velocity_ecliptic(self, jd):
        return self.state_ecliptic(jd)[1]

    def position_equatorial(self, jd):
        return ECLIPTIC_TO_EQUATORIAL @ self.position_ecliptic(jd)

    def velocity_equatorial(self, jd):
        return ECLIPTIC_TO_EQUATORIAL @ self.velocity_ecliptic(jd)
