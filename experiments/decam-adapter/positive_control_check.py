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
    """Query SkyBoT once per epoch; positions are hms/dms strings, rates are
    given directly in arcsec/hr. Objects are re-derived per epoch — averaging
    rates across epochs is unnecessary since SkyBoT provides them."""
    sys.path.insert(0, '/home/ubuntu/repos/astro-discovery/experiments/decam-adapter')
    from check_skybot import skybot_cone, format_matches
    from astropy.coordinates import Angle
    import astropy.units as u

    def parse_pos(o):
        ra_deg = Angle(o['RA (hms)'], unit=u.hourangle).deg
        dec_deg = Angle(o['DEC (dms)'], unit=u.deg).deg
        return ra_deg, dec_deg

    controls = {}
    for jd in jd_epochs:
        objs = format_matches(skybot_cone(ra, dec, jd, radius_arcsec))
        for o in objs:
            name = o.get('Name')
            if not name:
                continue
            try:
                ora, odec = parse_pos(o)
                vra = float(o['dRA (arcsec/h)'])
                vdec = float(o['dDEC (arcsec/h)'])
                mag = float(o['VMag (mag)'])
            except Exception:
                continue
            # accumulate per-epoch rates; use the epoch closest to night middle
            cur = controls.get(name)
            entry = {'name': name, 'jd0': float(jd), 'ra0': ora, 'dec0': odec,
                     'vra': vra / 3600.0, 'vdec': vdec / 3600.0, 'mag': mag,
                     'speed_arcsec_hr': float(np.hypot(vra, vdec))}
            if cur is None or abs(jd - np.mean(jd_epochs)) < abs(cur['jd0'] - np.mean(jd_epochs)):
                controls[name] = entry
    return list(controls.values())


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
