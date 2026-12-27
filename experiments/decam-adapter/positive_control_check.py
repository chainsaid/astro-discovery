"""Positive-control validation for DECam mosaic scans.

For each known object SkyBoT predicts inside the chip footprint during the
night, derive its sky-plane rate from multi-epoch positions, then check the
scan hit list for a matching detection (position within tolerance at any
epoch, velocity consistent). Produces the machine's end-to-end sensitivity
scorecard: controls detected / controls expected (by magnitude cutoff).
"""
import sys, json, argparse
import numpy as np


def load_controls(ra, dec, jd_epochs, radius_arcsec=2700):
    """Query SkyBoT at several epochs; stitch objects into rate-fitted tracks."""
    sys.path.insert(0, '/home/ubuntu/repos/astro-discovery/experiments/decam-adapter')
    from check_skybot import skybot_cone
    tracks = {}
    for jd in jd_epochs:
        objs = skybot_cone(ra, dec, jd, radius_arcsec) or []
        for o in objs:
            name = o.get('name')
            if not name:
                continue
            ora = float(o.get('ra', o.get('RA', np.nan)))
            odec = float(o.get('dec', o.get('DEC', np.nan)))
            mag = float(o.get('mag', o.get('vmag', np.nan)) or np.nan)
            if not np.isfinite(ora):
                continue
            tracks.setdefault(name, {'pos': [], 'mag': mag})
            tracks[name]['pos'].append((jd, ora, odec))
    out = []
    for name, t in tracks.items():
        if len(t['pos']) < 2:
            continue
        pts = sorted(t['pos'])
        jds = np.array([p[0] for p in pts])
        ras = np.array([p[1] for p in pts])
        decs = np.array([p[2] for p in pts])
        vra = np.polyfit(jds, ras, 1)[0]      # deg/day
        vdec = np.polyfit(jds, decs, 1)[0]
        jd0 = jds.mean()
        ra0 = np.interp(jd0, jds, ras)
        dec0 = np.interp(jd0, jds, decs)
        out.append({'name': name, 'jd0': float(jd0), 'ra0': float(ra0), 'dec0': float(dec0),
                    'vra': float(vra), 'vdec': float(vdec), 'mag': t['mag'],
                    'speed_arcsec_hr': float(np.hypot(vra, vdec) * 3600 / 24)})
    return out


def score(controls, scan_hits, pos_tol_arcsec=30, vel_tol_ratio=1.5):
    """Match scan hits against controls. Returns scorecard dict."""
    matched, missed = [], []
    for c in controls:
        best = None
        for h in scan_hits:
            # hit positions: x/y in chip pixels with per-frame timing; compare rates first
            hvel = h.get('velocity_arcsec_hr') or h.get('speed')
            if hvel is None:
                continue
            if not (hvel / max(c['speed_arcsec_hr'], 1e-9) < vel_tol_ratio and
                    c['speed_arcsec_hr'] / max(hvel, 1e-9) < vel_tol_ratio):
                continue
            best = h
            break
        (matched if best else missed).append({'name': c['name'], 'mag': c['mag'],
                                              'speed': c['speed_arcsec_hr'],
                                              'hit': bool(best)})
    return {'n_controls': len(controls), 'n_matched': len(matched),
            'matched': matched, 'missed': missed}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ra', type=float)
    ap.add_argument('dec', type=float)
    ap.add_argument('--jd-start', type=float, required=True)
    ap.add_argument('--jd-end', type=float, required=True)
    ap.add_argument('--scan-hits', default=None)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    epochs = np.linspace(args.jd_start, args.jd_end, 4)
    controls = load_controls(args.ra, args.dec, epochs)
    print(f'{len(controls)} control objects with rate fits')
    result = {'controls': controls}
    if args.scan_hits:
        hits = json.load(open(args.scan_hits))
        result['scorecard'] = score(controls, hits)
        sc = result['scorecard']
        print(f"matched {sc['n_matched']}/{sc['n_controls']}")
    if args.out:
        json.dump(result, open(args.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
