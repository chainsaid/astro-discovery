"""Terminal batch-20 verdict table + density/yield statement inputs."""
import json, glob, collections
rows=[]
for f in sorted(glob.glob('artifacts/ztf-batch20/ztf-confirm-*.json')):
    d=json.load(open(f))
    b=d['best']; c=b['target']['consistency']
    rows.append({
        'tag': f.split('ztf-confirm-')[1][:-5],
        'z': round(b['target']['z'],2), 'margin': round(b['margin'],2),
        'rho': round(b['rho_au'],1), 'med': c.get('median_flux_sigma'),
        'frac': c.get('fraction_significant'), 'consistent': c['consistent'],
        'exposures': d['exposures'], 'control_floor': round(b['control_max_z'],2),
    })
targets=json.load(open('artifacts/ztf-batch20-targets.json'))
status={f"{t['field']}-s{t['epoch']}-r{t['rank']}": t['status'] for t in targets}
print(f"completed {len(rows)}/{len(targets)}")
positives=[r for r in rows if r['consistent'] and r['margin']>4]
marginal=[r for r in rows if not (r['consistent'] and r['margin']>4) and r['margin']>3]
print(f"POSITIVE: {len(positives)}  marginal(3-4): {len(marginal)}  falsified-noise: {len(rows)-len(positives)-len(marginal)}")
for r in positives+marginal: print(' ',r)
byexpo=[r['exposures'] for r in rows]
print('exposures median', sorted(byexpo)[len(byexpo)//2], 'min', min(byexpo), 'max', max(byexpo))
out={'positives':positives,'marginal':marginal,'table':rows}
json.dump(out, open('artifacts/ztf-batch20/batch20-verdict-summary.json','w'), indent=1)
print('summary written')
