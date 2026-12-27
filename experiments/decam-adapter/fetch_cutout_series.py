"""Fetch a fixed sky-position cutout series across DECam epochs.

Uses the archive's own HDU footprint index (query_region hdu=True) to select
exposures that actually cover the position — file-level cone results include
pointings where the position never lands on silicon. Downloads each file,
extracts a cutout around the position from the covering HDU, deletes the bulk
file immediately (streaming discipline).

Usage: python fetch_cutout_series.py RA DEC [--size 512] [--epochs 8] [--out dir]
"""
import argparse
import json
import sys, os
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astroquery.noirlab import NOIRLab
from astropy.coordinates import SkyCoord
import astropy.units as u


def extract_cutout(data, x, y, size):
    ny, nx = data.shape
    # clamp the window into the CCD instead of rejecting: the position only
    # needs to be inside the cutout, not centered (edge-of-focal-plane pointings
    # would otherwise be systematically lost)
    x0 = min(max(0, int(round(x)) - size // 2), nx - size)
    y0 = min(max(0, int(round(y)) - size // 2), ny - size)
    if nx < size or ny < size:
        return None
    return data[y0:y0 + size, x0:x0 + size].astype(np.float32), (x0, y0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ra", type=float)
    ap.add_argument("dec", type=float)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--min-exptime", type=float, default=10.0)
    ap.add_argument("--filter", default=None, help="restrict to one filter letter, e.g. i")
    ap.add_argument("--night", default=None, help="restrict to exposures of one night YYYY-MM-DD (dense intra-night series)")
    ap.add_argument("--out", type=Path, default=Path("series"))
    ap.add_argument("--full-ccd", action="store_true", help="extract the entire covering CCD instead of a cutout window")
    ap.add_argument("--multi-ccd", action="store_true", help="extract EVERY science CCD into per-chip subdirectories (outdir/CHIPNAME/)")
    ap.add_argument("--max-chip-dist", type=float, default=None, help="in multi-ccd mode keep only chips whose center is within this many degrees of the target")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    coord = SkyCoord(ra=args.ra * u.degree, dec=args.dec * u.degree, frame="icrs")
    # Region query (not exact-point): full-CCD extraction makes every frame
    # valuable across its footprint, so select by region coverage and let the
    # nearest-CCD fallback handle frames whose covering CCD is off-center.
    res = NOIRLab.query_region(coord, radius="0.35" if (args.full_ccd or args.multi_ccd) else "0.001", hdu=True)
    import datetime
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    rows = [r for r in res if "_ooi_" in str(r["archive_filename"])
            and float(r["exposure"] or 0) >= args.min_exptime
            and str(r["filter"])[0] in (args.filter or "griz")
            and str(r["file_release_date"] or "9999")[:10] <= now[:10]]
    by_file = defaultdict(list)
    for r in rows:
        by_file[str(r["archive_filename"])].append(r)
    print(f"covering files: {len(by_file)}", flush=True)
    chosen = []
    for fname, group in by_file.items():
        group.sort(key=lambda r: int(r["hdu_idx"]))
        chosen.append(group[0])
    # Dedupe processing variants: one exposure can appear as several archive
    # files (a1/a2/...) sharing the same dateobs; keep the first.
    seen_exp = set()
    deduped = []
    for c in sorted(chosen, key=lambda r: str(r["file_dateobs"])):
        stamp = str(c["file_dateobs"])[:19]
        if stamp in seen_exp:
            continue
        seen_exp.add(stamp)
        deduped.append(c)
    chosen = deduped
    if args.night:
        # Chilean observing night N spans UTC date N evening (hour>=18) through
        # UTC date N+1 morning (hour<12) — a bare UTC-date match throws away
        # half the night and mislabels evening exposures of the previous night
        import datetime as _dt
        nxt = (_dt.date.fromisoformat(args.night) + _dt.timedelta(days=1)).isoformat()
        def _in_night(r):
            d = str(r["file_dateobs"])
            try:
                hh = int(d[11:13])
            except Exception:
                return False
            return (d[:10] == args.night and hh >= 18) or (d[:10] == nxt and hh < 12)
        chosen = [r for r in chosen if _in_night(r)]
    if len(chosen) > args.epochs:
        idx = np.linspace(0, len(chosen) - 1, args.epochs).round().astype(int)
        chosen = [chosen[i] for i in sorted(set(idx))]
    chosen = [c for k, c in enumerate(chosen) if k % args.shards == args.shard]
    print(f"selected epochs: {len(chosen)} (shard {args.shard}/{args.shards})", flush=True)
    # Purge stale cutouts from runs with different extraction mode: the night
    # pipeline scans every sidecar in the directory, so mixing full-CCD and
    # small-cutout epochs corrupts the cube.
    req = [round(args.ra, 6), round(args.dec, 6), int(args.size)]
    if not chosen:
        # No exposures in the requested mode: leftover cutouts of the opposite
        # mode would be scanned as if they were this series — remove them and
        # any derived products, and signal failure so drivers do not scan.
        # (In multi-ccd mode the root-level cleanup is skipped — chip dirs are
        # independent series — but an empty selection is still a failure.)
        if args.multi_ccd:
            print("no epochs selected for mosaic fetch", flush=True)
            sys.exit(1)
        leftovers = []
        for meta in args.out.glob("cutout-*.json"):
            try:
                cached_mode = bool(json.loads(meta.read_text()).get("full_ccd"))
            except Exception:
                cached_mode = None
            if cached_mode != bool(args.full_ccd):
                leftovers.append(meta)
                continue
            # Same mode but a different request (other night/pointing) is
            # also stale in this directory: merge/night-pipeline consume
            # every sidecar without checking provenance.
            try:
                cached_req = json.loads(meta.read_text()).get("request")
            except Exception:
                cached_req = None
            if cached_req != req:
                leftovers.append(meta)
        if leftovers:
            for meta in leftovers:
                meta.with_suffix(".npz").unlink(missing_ok=True)
                meta.unlink(missing_ok=True)
            for stale in ("residual-cube.npz", "scan-results.npz", "scan-hits.json",
                          "triage-results.json", "series-index.json"):
                (args.out / stale).unlink(missing_ok=True)
            print("no epochs selected; cleared opposite-mode series", flush=True)
        sys.exit(1)
    if chosen and not args.multi_ccd:
        purged = False
        for meta in args.out.glob("cutout-*.json"):
            try:
                cached_mode = bool(json.loads(meta.read_text()).get("full_ccd"))
            except Exception:
                cached_mode = None
            if cached_mode != bool(args.full_ccd):
                npz = meta.with_suffix(".npz")
                meta.unlink(missing_ok=True)
                npz.unlink(missing_ok=True)
                purged = True
                print(f"purged stale cutout {meta.name}", flush=True)
        if purged:
            # Series composition changed: derived cubes and scan products are
            # stale regardless of frame-count coincidences.
            for stale in ("residual-cube.npz", "scan-results.npz", "scan-hits.json",
                          "triage-results.json", "series-index.json"):
                (args.out / stale).unlink(missing_ok=True)


    if args.multi_ccd and args.night:
        # A mosaic directory is a single-night series per chip: frames from a
        # different night would be indexed into the same series and scanned
        # with the wrong time baseline.
        for cd in sorted(args.out.iterdir()) if args.out.exists() else []:
            if not cd.is_dir():
                continue
            for mj in sorted(cd.glob("cutout-*.json"))[:1]:
                try:
                    raw = json.loads(mj.read_text()).get("date_obs", "")
                    odate, ohh = raw[:10], int(raw[11:13] or 0)
                    import datetime as _dt2
                    other = odate if ohh >= 18 else (
                        (_dt2.date.fromisoformat(odate) - _dt2.timedelta(days=1)).isoformat()
                        if ohh < 12 else odate)
                except Exception:
                    continue
                if other and other != args.night:
                    print(f"refusing mixed-night mosaic dir: {cd} has {other}, requested {args.night}", flush=True)
                    sys.exit(1)

    # Single-purpose directory invariant: cached frames whose request tuple
    # (pointing/size) does not match are stale. Purge them and invalidate
    # derived products — otherwise a retargeted fetch leaves cubes and scan
    # results describing the previous pointing.
    reqt = [round(args.ra, 6), round(args.dec, 6), int(args.size)]
    def purge_mismatched(d):
        purged = False
        for mj in sorted(d.glob("cutout-*.json")):
            try:
                m = json.loads(mj.read_text())
            except Exception:
                m = None
            try:
                fresh = time.time() - mj.stat().st_mtime < 120
            except OSError:
                fresh = False
            if fresh:
                continue  # a sibling shard may be mid-write on this file
            if m is None or m.get("request") != reqt:
                mj.unlink(missing_ok=True)
                (d / mj.name.replace(".json", ".npz")).unlink(missing_ok=True)
                purged = True
        if purged:
            for stale in ("residual-cube.npz", "scan-results.npz", "scan-hits.json",
                          "triage-results.json", "series-index.json"):
                (d / stale).unlink(missing_ok=True)
    if args.multi_ccd and args.out.exists():
        import re as _re
        for cd in sorted(args.out.iterdir()):
            # only mosaic-chip-shaped dirs: unrelated nested series in the
            # output root are not ours to purge
            if cd.is_dir() and _re.match(r"^[NS]\d+$", cd.name):
                purge_mismatched(cd)
    elif args.out.exists():
        purge_mismatched(args.out)
    # Orphaned partial downloads from killed runs: each retry uses a fresh
    # pid-named tmp path, so without cleanup repeated truncations fill the disk.
    for orphan in args.out.glob("bulk.*.fits.fz"):
        # only delete stale orphans: concurrent shards hold live tmp files
        # in the same directory (unlinking a live download corrupts it)
        try:
            if time.time() - orphan.stat().st_mtime > 1800:
                orphan.unlink(missing_ok=True)
        except OSError:
            pass
    series = []
    for r in chosen:
        name = str(r["archive_filename"]).split("/")[-1]
        stamp = str(r["file_dateobs"])[:19].replace(":", "").replace(" ", "T")
        out = args.out / f"cutout-{stamp}-{name.replace('.fits.fz', '')}.npz"
        meta_path = args.out / out.name.replace(".npz", ".json")
        if not args.multi_ccd and out.exists() and not meta_path.exists():
            # Interrupted write: npz without its metadata is unusable.
            out.unlink()
        if not args.multi_ccd and out.exists():
            cached = json.loads(meta_path.read_text())
            req = [round(args.ra, 6), round(args.dec, 6), int(args.size)]
            if cached.get("request") == req and bool(cached.get("full_ccd")) == bool(args.full_ccd):
                lock_path = args.out / "series-ccd-lock.json"
                evicted = False
                if args.full_ccd and lock_path.exists():
                    try:
                        lockd = json.loads(lock_path.read_text())
                        if abs(float(lockd.get("ra", args.ra)) - args.ra) < 0.05 and abs(float(lockd.get("dec", args.dec)) - args.dec) < 0.05:
                            lk = lockd.get("hdu")
                            if lk and cached.get("hdu") != lk:
                                print(f"cached frame on {cached.get('hdu')} but series locked to {lk}, dropping:", out.name, flush=True)
                                out.unlink(missing_ok=True)
                                meta_path.unlink(missing_ok=True)
                                for stale in ("residual-cube.npz", "scan-results.npz", "scan-hits.json",
                                              "triage-results.json", "series-index.json"):
                                    (args.out / stale).unlink(missing_ok=True)
                                evicted = True
                                # fall through to refetch: the same exposure
                                # yields the locked chip on re-extraction
                    except Exception:
                        pass
                if not evicted:
                    series.append(cached)
                    print("cached:", out.name, flush=True)
                    continue
            print("cache stale (position/size changed), refetching:", out.name, flush=True)
        url = f"https://astroarchive.noirlab.edu/api/retrieve/{str(r['md5sum'])}/"
        tmp = args.out / f"bulk.{args.shard}.{os.getpid()}.fits.fz"
        print("downloading:", name, flush=True)
        try:
            urllib.request.urlretrieve(url, tmp)
        except Exception as exc:
            print("download failed:", type(exc).__name__, str(exc)[:100], flush=True)
            continue
        try:
            with fits.open(tmp) as hdul:
                if args.multi_ccd:
                    # Mosaic mode: every science CCD becomes its own series in a
                    # per-chip subdirectory. The single-CCD pipeline then treats
                    # each chip dir as an ordinary series — no locking needed
                    # because a chip always covers the same sky.
                    wrote = 0
                    for cand in hdul:
                        if cand.header.get("NAXIS") != 2:
                            continue
                        if args.max_chip_dist is not None:
                            try:
                                cw = WCS(cand.header)
                                cnra, cndec = cw.all_pix2world(int(cand.header["NAXIS1"]) / 2, int(cand.header["NAXIS2"]) / 2, 0)
                                import math as _m
                                ddra = _m.degrees(_m.atan2(_m.sin(_m.radians(float(cnra) - args.ra)), _m.cos(_m.radians(float(cnra) - args.ra)))) * _m.cos(_m.radians(args.dec))
                                dddec = float(cndec) - args.dec
                                if (ddra * ddra + dddec * dddec) ** 0.5 > args.max_chip_dist:
                                    continue
                            except Exception:
                                continue
                        chip = cand.name
                        chipdir = args.out / chip
                        chipdir.mkdir(exist_ok=True)
                        cout = chipdir / out.name
                        metaout = chipdir / out.name.replace(".npz", ".json")
                        if cout.exists() and metaout.exists():
                            try:
                                json.loads(metaout.read_text())
                                continue
                            except Exception:
                                # interrupted write left truncated metadata:
                                # re-extract rather than skipping forever
                                cout.unlink(missing_ok=True)
                                metaout.unlink(missing_ok=True)
                        data = cand.data.astype(np.float32)
                        meta = {
                            "request": [round(args.ra, 6), round(args.dec, 6), int(args.size)],
                            "archive_filename": str(r["archive_filename"]),
                            "date_obs": str(r["file_dateobs"]),
                            "filter": str(r["filter"])[0],
                            "exptime": float(r["exposure"]),
                            "hdu": chip,
                            "xy_in_ccd": [float("nan"), float("nan")],
                            "cutout_origin_in_ccd": [0, 0],
                            "full_ccd": True,
                            "skybrite": float(cand.header.get("SKYBRITE", np.nan)),
                            "skysigma": float(cand.header.get("SKYSIGMA", np.nan)),
                            "fwhm_px": float(cand.header.get("FWHM", np.nan)),
                            "md5": str(r["md5sum"]),
                            "wcs_header": dict(cand.header),
                        }
                        np.savez_compressed(cout, cutout=data)
                        # atomic publish: concurrent shards index/scan these
                        # files and must never read a half-written sidecar
                        tmpmeta = metaout.with_suffix(".json.tmp")
                        tmpmeta.write_text(json.dumps(meta, default=str))
                        tmpmeta.replace(metaout)
                        for stale in ("residual-cube.npz", "scan-results.npz", "scan-hits.json",
                                      "triage-results.json"):
                            (chipdir / stale).unlink(missing_ok=True)
                        wrote += 1
                    print(f"  mosaic: wrote {wrote} chips", flush=True)
                    continue
                # header-only scan: touching .data on every HDU decompresses
                # all 60 CCDs (~2 GiB) per exposure. Shape and WCS are
                # available from headers alone; only the covering CCD's pixels
                # are ever loaded.
                hdu, x, y = None, None, None
                for cand in hdul:
                    if cand.header.get("NAXIS") != 2:
                        continue
                    try:
                        w = WCS(cand.header)
                        cx, cy = w.all_world2pix(args.ra, args.dec, 0)
                    except Exception:
                        continue
                    nx, ny = int(cand.header["NAXIS1"]), int(cand.header["NAXIS2"])
                    if 0 <= cx < nx and 0 <= cy < ny:
                        hdu, x, y = cand, float(cx), float(cy)
                        break
                if hdu is None and args.full_ccd:
                    # Region-coverage frames need not contain the exact target:
                    # full-CCD extraction is useful across the whole footprint,
                    # so take the HDU whose center is nearest the target.
                    best = None
                    for cand in hdul:
                        if cand.header.get("NAXIS") != 2:
                            continue
                        try:
                            w = WCS(cand.header)
                            nx, ny = int(cand.header["NAXIS1"]), int(cand.header["NAXIS2"])
                            cx, cy = w.all_world2pix(args.ra, args.dec, 0)
                            dist = max(abs(cx - nx / 2) - nx / 2, abs(cy - ny / 2) - ny / 2)
                            if best is None or dist < best[0]:
                                best = (dist, cand, float(cx), float(cy))
                        except Exception:
                            continue
                    if best is not None:
                        _, hdu, x, y = best
                if hdu is None:
                    print("  no covering HDU found in file", flush=True)
                    continue
                if args.full_ccd:
                    # CCD-consistency lock: frames extracted from different mosaic
                    # CCDs cover different sky and cannot be stacked into one
                    # series. Lock the series to the first frame's CCD and — rather
                    # than skipping exposures whose nearest chip differs — extract
                    # the locked chip from every mosaic: it exists in each one and
                    # keeps covering the same sky no matter where the target drifts.
                    lock_path = args.out / "series-ccd-lock.json"
                    lock = None
                    if lock_path.exists():
                        try:
                            lockd = json.loads(lock_path.read_text())
                            # a lock from a different pointing must not block a new
                            # series in the same directory
                            if abs(float(lockd.get("ra", args.ra)) - args.ra) < 0.05 and abs(float(lockd.get("dec", args.dec)) - args.dec) < 0.05:
                                lock = lockd.get("hdu")
                            else:
                                lock_path.unlink(missing_ok=True)
                        except Exception:
                            lock = None
                    if lock is None:
                        lock_path.write_text(json.dumps({"hdu": hdu.name, "ra": round(args.ra, 6), "dec": round(args.dec, 6)}))
                    elif hdu.name != lock:
                        named = None
                        for cand in hdul:
                            if cand.header.get("NAXIS") == 2 and cand.name == lock:
                                named = cand
                                break
                        if named is None:
                            print(f"  locked chip {lock} absent in mosaic, skipping", flush=True)
                            continue
                        try:
                            w = WCS(named.header)
                            cx, cy = w.all_world2pix(args.ra, args.dec, 0)
                            hdu, x, y = named, float(cx), float(cy)
                        except Exception:
                            print(f"  locked chip {lock} WCS failed, skipping", flush=True)
                            continue
                if args.full_ccd:
                    got = (hdu.data.astype(np.float32), (0, 0))
                else:
                    got = extract_cutout(hdu.data, x, y, args.size)
                if got is None:
                    print(f"  too close to CCD edge ({hdu.name} x={x:.0f} y={y:.0f})", flush=True)
                    continue
                cut, (x0, y0) = got
                meta = {
                    "request": [round(args.ra, 6), round(args.dec, 6), int(args.size)],
                    "archive_filename": str(r["archive_filename"]),
                    "date_obs": str(r["file_dateobs"]),
                    "filter": str(r["filter"])[0],
                    "exptime": float(r["exposure"]),
                    "hdu": hdu.name,
                    "xy_in_ccd": [x, y],
                    "cutout_origin_in_ccd": [x0, y0],
                    "full_ccd": bool(args.full_ccd),
                    "skybrite": float(hdu.header.get("SKYBRITE", np.nan)),
                    "skysigma": float(hdu.header.get("SKYSIGMA", np.nan)),
                    "fwhm_px": float(hdu.header.get("FWHM", np.nan)),
                    "md5": str(r["md5sum"]),
                    "wcs_header": dict(hdu.header),
                }
                np.savez_compressed(out, cutout=cut)
                metap = args.out / out.name.replace(".npz", ".json")
                tmpmeta = metap.with_suffix(".json.tmp")
                tmpmeta.write_text(json.dumps(meta, default=str))
                tmpmeta.replace(metap)
                series.append(meta)
                # A deeper series invalidates every downstream product: the cube,
                # the scan, and the triage all assumed the old frame set.
                for stale in ("residual-cube.npz", "scan-results.npz", "scan-hits.json",
                              "triage-results.json"):
                    (args.out / stale).unlink(missing_ok=True)
                print(f"  ok: {hdu.name} x={x:.0f} y={y:.0f} sky={meta['skybrite']:.0f}+-{meta['skysigma']:.1f}", flush=True)
        finally:
            tmp.unlink(missing_ok=True)
        time.sleep(5)  # throttle: IRSA lesson
    if not args.multi_ccd:
        # Index ALL frames present in the directory, not just this shard's:
        # parallel shards each see only their own chosen subset, and the last
        # finisher would otherwise publish a partial series. Night/band
        # filtering matches the mosaic path so excluded frames never scan.
        full = []
        for mj in sorted(args.out.glob("cutout-*.json")):
            try:
                m = json.loads(mj.read_text())
            except Exception:
                continue
            if args.night and str(m.get("date_obs", ""))[:10] != args.night:
                continue
            if args.filter and str(m.get("filter", ""))[:1] != args.filter[:1]:
                continue
            if m.get("request") != [round(args.ra, 6), round(args.dec, 6), int(args.size)]:
                # cached frame from another pointing/size/epoch selection:
                # indexing it would let an older field displace the requested one
                continue
            full.append(m)
        (args.out / "series-index.json").write_text(json.dumps(full, indent=1, default=str))
        print(f"series complete: {len(full)} epochs indexed ({len(series)} this shard)", flush=True)
    else:
        # per-chip series indexes (night-filtered: mixed-night frames must
        # never enter one series — the scan assumes a single-night baseline)
        chips = {}
        for cd in sorted(args.out.iterdir()):
            if not cd.is_dir():
                continue
            idx = []
            for mj in sorted(cd.glob("cutout-*.json")):
                m = json.loads(mj.read_text())
                if args.night and str(m.get("date_obs", ""))[:10] != args.night:
                    continue
                if args.filter and str(m.get("filter", ""))[:1] != args.filter[:1]:
                    continue
                if m.get("request") != [round(args.ra, 6), round(args.dec, 6), int(args.size)]:
                    continue
                idx.append(m)
            if not idx:
                # no frames of the requested night/band in this chip: it is
                # simply not part of this fetch. Any existing index and scan
                # products describe the chip's own valid data — leaving them
                # untouched is correct (and parallel shards may still be
                # filling this chip, so deletion would race their writes).
                continue
            if idx:
                cur = cd / "series-index.json"
                try:
                    prior_idx = json.loads(cur.read_text()) if cur.exists() else None
                except Exception:
                    prior_idx = None
                newtext = json.dumps(idx, indent=1, default=str)
                # canonical-reserialize comparison: nan-bearing metadata (some
                # chips lack SKYSIGMA) makes parsed comparison always-unequal,
                # and compact-json rewrites make raw text comparison spurious
                prior_canon = json.dumps(prior_idx, indent=1, default=str) if prior_idx is not None else None
                if prior_canon != newtext:
                    cur.write_text(newtext)
                    # index composition changed: the cube references specific
                    # epochs and load_series rejects mismatches, so derived
                    # products built from the old index are unusable
                    for stale in ("residual-cube.npz", "scan-results.npz", "scan-hits.json",
                                  "triage-results.json"):
                        (cd / stale).unlink(missing_ok=True)
        print("mosaic series complete", flush=True)


if __name__ == "__main__":
    main()
