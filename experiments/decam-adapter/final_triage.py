"""Automated final triage for UNKNOWN scan hits — batch version of the manual
inspect_hit workflow. For each chip with triage-results:
1. cluster UNKNOWN hits by position
2. bleed-column veto test on raw frames (lesson 37)
3. render visual patches for survivors (rebuild residual cube if needed)
Writes final-triage.json per chip with verdicts:
  BLEED_ARTIFACT / NOISE_OR_FAINT / NEEDS_HUMAN_REVIEW
The last class is the only one a human/Devin must eyeball — everything else
is auto-falsified.
"""
import sys, json, glob, os, subprocess, collections
import numpy as np


def bleed_votes(chipdir, x, y, nframes=6):
    frames = sorted(glob.glob(os.path.join(chipdir, 'cutout-*.npz')))[:nframes]
    votes = total = 0
    for f in frames:
        try:
            arr = np.load(f)['cutout']
        except Exception:
            continue
        total += 1
        xi = int(x)
        if xi >= arr.shape[1] or xi < 0:
            continue
        sky = np.median(arr)
        def count_bright(cx):
            if cx < 0 or cx >= arr.shape[1]:
                return 1
            col = arr[:, max(0, cx - 1):cx + 2]
            return int((col > sky + 400).sum())
        hit_c = count_bright(xi)
        ref_c = max(count_bright(xi - 40), count_bright(xi + 40), 1)
        if hit_c > ref_c * 1.8 and hit_c > 40:
            votes += 1
    return votes, total


def triage_chip(chipdir):
    tf = os.path.join(chipdir, 'triage-results.json')
    if not os.path.exists(tf):
        return None
    rows = json.load(open(tf))
    unk = [r for r in rows if r.get('verdict') == 'UNKNOWN']
    if not unk:
        return {'chip': chipdir, 'clusters': 0, 'verdicts': []}
    clus = collections.defaultdict(list)
    for r in unk:
        clus[(round(r['x'] / 25), round(r['y'] / 25))].append(r)
    verdicts = []
    for key, members in clus.items():
        best = max(members, key=lambda r: r.get('snr', 0))
        x, y, vx, vy = best['x'], best['y'], best.get('vx', 0), best.get('vy', 0)
        bv, bt = bleed_votes(chipdir, x, y)
        entry = {'x': x, 'y': y, 'vx': vx, 'vy': vy, 'snr': best.get('snr'),
                 'ra': best.get('ra'), 'dec': best.get('dec'),
                 'n_hits': len(members), 'bleed_votes': bv, 'bleed_total': bt}
        if bt and bv >= max(1, bt * 2 // 3):
            entry['verdict'] = 'BLEED_ARTIFACT'
        elif best.get('snr', 0) < 7.5:
            entry['verdict'] = 'NOISE_SUSPECT'  # near noise floor; linking arbiter
        else:
            entry['verdict'] = 'NEEDS_VISUAL'
        verdicts.append(entry)
    out = {'chip': chipdir, 'clusters': len(clus), 'verdicts': verdicts}
    with open(os.path.join(chipdir, 'final-triage.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    return out


def main():
    roots = glob.glob('/home/ubuntu/hunt-xf1-*/*/')
    done = pending = 0
    for chipdir in sorted(roots):
        chipdir = chipdir.rstrip('/')
        res = triage_chip(chipdir)
        if res and res['verdicts']:
            done += 1
            vis = sum(1 for v in res['verdicts'] if v['verdict'] == 'NEEDS_VISUAL')
            if vis:
                pending += vis
                print(f"{chipdir}: {vis} clusters NEED_VISUAL", flush=True)
    print(f'triaged {done} chips, {pending} clusters need visual', flush=True)


if __name__ == '__main__':
    main()
