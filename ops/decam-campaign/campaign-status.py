#!/usr/bin/env python3
"""Generate campaign-results/STATUS.md — the live scoreboard, committed every sync."""
import json, glob, collections, os, subprocess, datetime

out = []
now = datetime.datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')
scanned = glob.glob('/home/ubuntu/hunt-xf1-*/*/scan-results.npz')
per_night = collections.Counter(s.split('hunt-xf1-')[1][:8] for s in scanned)
known = set()
unk_chips = 0
total_series = len(set(glob.glob('/home/ubuntu/hunt-xf1-*/*/')))
for f in glob.glob('/home/ubuntu/hunt-xf1-*/*/triage-results.json'):
    try:
        rows = json.load(open(f))
    except Exception:
        continue
    if any(r.get('verdict') == 'UNKNOWN' for r in rows):
        unk_chips += 1
    for r in rows:
        for m in (r.get('skybot_matches') or []):
            if m.get('name'):
                known.add(m['name'])

links = sorted(glob.glob('/home/ubuntu/mosaic-links/*.json'))
out.append(f'# DECam X1 campaign status — auto-generated {now}')
out.append('')
out.append(f'- chips scanned: **{len(scanned)}** / ~270 (per night: {dict(per_night)})')
out.append(f'- catalogued asteroids blindly recovered: **{len(known)}**')
out.append(f'  - {", ".join(sorted(known))}')
out.append(f'- chips with UNKNOWN hits pending final triage: {unk_chips}')
out.append(f'- cross-night link files: {len(links)}')
out.append('')
out.append('Confirmed leads (unknown objects surviving visual inspection): **none yet**')
out.append('')
out.append('ZTF confirmation line: closed 2026-12-30 — 492 candidates confirmed, zero real.')
open('/home/ubuntu/repos/astro-discovery/campaign-results/STATUS.md', 'w').write('\n'.join(out) + '\n')
print('status written')
