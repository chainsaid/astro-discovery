"""Research catalogs and an incremental matching index.

Each catalog object is a single JSON file at catalogs/<kind>/<id>.json.
Git carries the edit history; records carry no version field.
"""
import hashlib
import itertools
import json
import math
import os
import re
import sqlite3
import tempfile
from contextlib import closing
from datetime import date
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

KINDS = ("data", "methods", "hypotheses")
TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
SCHEMA = """
CREATE TABLE IF NOT EXISTS records (
 kind TEXT, id TEXT, digest TEXT,
 PRIMARY KEY(kind,id));
CREATE TABLE IF NOT EXISTS matches (
 key TEXT PRIMARY KEY, data_ref TEXT, method_ref TEXT, hypothesis_ref TEXT,
 active INTEGER NOT NULL, payload TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS match_events (
 event_id INTEGER PRIMARY KEY, key TEXT NOT NULL, payload TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS outcomes (
 run_id TEXT PRIMARY KEY, key TEXT NOT NULL, status TEXT NOT NULL, note TEXT NOT NULL);
"""


class CatalogError(ValueError):
    pass


def _check(predicate, message):
    if not predicate:
        raise CatalogError(message)


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def _number(v):
    return type(v) in (int, float) and math.isfinite(v)


def _text(v):
    return isinstance(v, str) and bool(v.strip())


def _caps(v):
    return isinstance(v, list) and bool(v) and all(_text(x) and TOKEN.fullmatch(x) for x in v) and len(v) == len(set(v))


def _region(value):
    _check(isinstance(value, dict), "coverage must be an object")
    for key, lo, hi in (("ra", 0, 360), ("dec", -90, 90), ("radius", 0, 180)):
        v = value.get(key)
        bounded = _number(v) and lo <= v <= hi
        _check(bounded and (key != "ra" or v < 360) and (key != "radius" or v > 0), f"invalid {key}")
    try:
        start, end = (date.fromisoformat(value.get(k, "")) for k in ("start", "end"))
        _check(start.isoformat() == value["start"] and end.isoformat() == value["end"], "dates must be YYYY-MM-DD")
    except (TypeError, ValueError) as exc:
        raise CatalogError("region requires ISO start and end dates") from exc
    _check(start <= end, "start must not follow end")


def _speed(v):
    _check(isinstance(v, list) and len(v) == 2 and all(_number(x) for x in v) and 0 <= v[0] <= v[1],
           "speed_px_day must be an increasing nonnegative range")


def _source(v):
    if not _text(v):
        return False
    try:
        url = urlsplit(v)
        return url.scheme == "https" and bool(url.hostname) and url.username is None and url.password is None
    except ValueError:
        return False


def validate(r):
    _check(isinstance(r, dict), "record must be an object")
    kind = r.get("kind")
    _check(kind in KINDS, "invalid catalog kind")
    _check(_text(r.get("id")) and TOKEN.fullmatch(r["id"]), "invalid id")
    _check("version" not in r, "version is retired: edit the record in place and let git carry the history")
    _check(_text(r.get("title")), "title is required")
    sources = r.get("sources")
    _check(isinstance(sources, list) and bool(sources) and all(_source(v) for v in sources), "HTTPS sources are required")
    if kind == "data":
        _region(r.get("coverage"))
        _check(_text(r.get("instrument")), "instrument is required")
        _check(_caps(r.get("capabilities")), "data capabilities are required")
    if kind == "methods":
        _check(_caps(r.get("capabilities")), "method capabilities are required")
        _speed(r.get("speed_px_day"))
        p = r.get("entrypoint")
        _check(_text(p) and "\\" not in p and ":" not in p and not PurePosixPath(p).is_absolute()
               and ".." not in PurePosixPath(p).parts, "entrypoint must be repository-relative")
    if kind == "hypotheses":
        _region(r.get("discovery"))
        _region(r.get("validation"))
        _speed(r.get("speed_px_day"))
        for key in ("discovery_capabilities", "validation_capabilities"):
            _check(_caps(r.get(key)), f"{key} are required")
        for key in ("prediction", "alternative", "rejection"):
            _check(_text(r.get(key)), f"{key} is required")
    try:
        _json(r)
    except (ValueError, TypeError) as exc:
        raise CatalogError("record is not valid JSON") from exc
    return r


def _ref(r):
    return r["id"]


def _identity(r):
    return r["kind"], r["id"]


def _path(root, r):
    return Path(root) / r["kind"] / f"{r['id']}.json"


def read_record(path):
    try:
        return validate(json.loads(Path(path).read_text(encoding="utf-8")))
    except (OSError, ValueError) as exc:
        raise CatalogError(f"{path}: {exc}") from exc


def curate(root, record):
    """Accept one reviewed record, creating or updating its single file in place."""
    r = validate(record)
    path = _path(root, r)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and _json(read_record(path)) == _json(r):
        return False
    encoded = json.dumps(r, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    fd, tmpname = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(encoded)
    Path(tmpname).replace(path)
    return True


def load_catalogs(root):
    _check(Path(root).is_dir(), f"catalog directory not found: {root}")
    rows = []
    for kind in KINDS:
        for path in sorted((Path(root) / kind).glob("*.json")):
            r = read_record(path)
            _check(_path(root, r) == path, f"record identity does not match filename: {path}")
            rows.append(r)
    return rows


def _contains(site, request):
    # Spherical distance avoids an RA=0 discontinuity and behaves at the poles.
    if site["start"] > request["start"] or site["end"] < request["end"]:
        return False
    a, b = map(math.radians, (site["dec"], request["dec"]))
    dl = math.radians(site["ra"] - request["ra"])
    h = math.sin((a-b)/2)**2 + math.cos(a)*math.cos(b)*math.sin(dl/2)**2
    distance = math.degrees(2 * math.asin(math.sqrt(max(0, min(1, h)))))
    return site["radius"] == 180 or distance + request["radius"] <= site["radius"] + 1e-10


def _eligible_validation(primary, h, data):
    return (data["instrument"].casefold().strip() != primary["instrument"].casefold().strip()
            and set(h["validation_capabilities"]) <= set(data["capabilities"])
            and _contains(data["coverage"], h["validation"]))


def _readiness(d, m, h, data):
    if not _contains(d["coverage"], h["discovery"]):
        return "blocked", "discovery_coverage", []
    if not set(h["discovery_capabilities"]) <= set(d["capabilities"]) & set(m["capabilities"]):
        return "blocked", "discovery_capabilities", []
    a, b = h["speed_px_day"]
    lo, hi = m["speed_px_day"]
    if not (lo <= a and b <= hi):
        return "blocked", "method_speed", []
    validation = sorted(_ref(x) for x in data if _eligible_validation(d, h, x))
    if not validation:
        return "blocked", "missing_independent_data", []
    return "ready", "eligible_for_review", validation


def _open(path):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(p)
    table = c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='records'").fetchone()
    if table and "version" in {row[1] for row in c.execute("PRAGMA table_info(records)")}:
        c.close()
        raise CatalogError(f"legacy versioned state index: {p}; rebuilding with discover restores matches but not outcomes or audit history, so archive the file first if they matter, then remove it and rerun discover")
    c.executescript(SCHEMA)
    return c


def discover(root, db):
    """Match records affected by content changes and retain earlier decisions."""
    rows = load_catalogs(root)
    hashes = {_identity(r): hashlib.sha256(_json(r).encode()).hexdigest() for r in rows}
    _check(len(hashes) == len(rows), "duplicate record identity in catalogs")
    by_kind = {k: [r for r in rows if r["kind"] == k] for k in KINDS}
    with closing(_open(db)) as c, c:
        c.execute("BEGIN IMMEDIATE")
        previous = {(k, i): d for k, i, d in c.execute("SELECT kind,id,digest FROM records")}
        for key in previous:
            _check(key in hashes, f"indexed record removed: {key}; restore it or rebuild the index")
        changed = {key for key, digest in hashes.items() if previous.get(key) != digest}
        c.executemany("INSERT OR REPLACE INTO records VALUES (?,?,?)", [(*key, hashes[key]) for key in changed])
        results = []
        if changed:
            # Catalogs are small, so any content change re-evaluates every combination:
            # a validation-data edit can make a combo ineligible, which eligibility-only
            # skip logic would miss. Unchanged payloads produce no new match events.
            evaluated_keys = set()
            ds = by_kind["data"]
            for d, m, h in itertools.product(ds, by_kind["methods"], by_kind["hypotheses"]):
                # Data caps unrelated to the discovery side never create a primary search.
                if not set(h["discovery_capabilities"]) <= set(d["capabilities"]):
                    continue
                status, reason, refs = _readiness(d, m, h, ds)
                ids = list(map(_ref, (d, m, h)))
                key = hashlib.sha256(_json(ids).encode()).hexdigest()
                evaluated_keys.add(key)
                payload = dict(key=key, data=ids[0], method=ids[1], hypothesis=ids[2], status=status,
                               reason=reason, validation=refs, prediction=h["prediction"],
                               alternative=h["alternative"], rejection=h["rejection"], active=True)
                encoded = _json(payload)
                old = c.execute("SELECT payload, active FROM matches WHERE key=?", (key,)).fetchone()
                if old is None:
                    c.execute("INSERT INTO matches VALUES (?,?,?,?,1,?)", (key, *ids, encoded))
                elif old[0] != encoded or not old[1]:
                    # Republish payload changes and reactivate a brief restored after
                    # a prefilter exclusion even when its payload is unchanged.
                    c.execute("UPDATE matches SET payload=?, active=1 WHERE key=?", (encoded, key))
                if old is None or old[0] != encoded:
                    c.execute("INSERT INTO match_events(key,payload) VALUES (?,?)", (key, encoded))
                results.append(payload)
            # A combination that no longer passes the discovery-capability prefilter is
            # never re-evaluated; its stale active brief must not survive the edit.
            active = [row[0] for row in c.execute("SELECT key FROM matches WHERE active=1")]
            for key in active:
                if key not in evaluated_keys:
                    row = c.execute("SELECT payload FROM matches WHERE key=?", (key,)).fetchone()
                    retired = dict(json.loads(row[0]), active=False)
                    encoded_retired = _json(retired)
                    c.execute("UPDATE matches SET payload=?, active=0 WHERE key=?", (encoded_retired, key))
                    if row[0] != encoded_retired:
                        c.execute("INSERT INTO match_events(key,payload) VALUES (?,?)", (key, encoded_retired))
        return dict(changed=len(changed), evaluated=len(results),
                    ready=sum(x["status"] == "ready" for x in results),
                    blocked=sum(x["status"] == "blocked" for x in results), matches=results)


def status_report(db):
    with closing(_open(db)) as c:
        matches = [json.loads(row[0]) for row in c.execute("SELECT payload FROM matches WHERE active=1 ORDER BY hypothesis_ref,key")]
        outcomes = [dict(zip(("run_id","key","status","note"), row)) for row in
                    c.execute("SELECT run_id,key,status,note FROM outcomes ORDER BY run_id")]
    return dict(matches=matches, outcomes=outcomes)


def record_outcome(db, key, run_id, status, note):
    """Attach a human-reviewed outcome, including inconclusive exploratory runs."""
    _check(status in {"inconclusive", "candidate", "rejected", "supported"}, "invalid outcome status")
    _check(_text(run_id) and _text(note), "run_id and note are required")
    with closing(_open(db)) as c, c:
        c.execute("BEGIN IMMEDIATE")
        match = c.execute("SELECT payload FROM matches WHERE key=?", (key,)).fetchone()
        _check(match is not None, "unknown match key")
        if status == "supported":
            _check(json.loads(match[0])["status"] == "ready", "a supported outcome needs a recorded independent dataset")
        old = c.execute("SELECT key,status,note FROM outcomes WHERE run_id=?", (run_id,)).fetchone()
        if old:
            _check(old == (key, status, note), "run_id already has a different outcome")
            return False
        c.execute("INSERT INTO outcomes VALUES (?,?,?,?)", (run_id, key, status, note))
        return True
