import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, '.')
from orbit_fit import json_ready
from orbit_ephemeris import cartesian_posterior_states
from ztf_cross_filter_check import masked_local_inverse_variance
from ztf_posterior_scan import load_exposures, scan_posterior

BASE = Path('.')
data = json.loads((BASE/'orbit-state-posterior-tess-only-oracle.json').read_text())
# patch the least-squares shape cartesian_posterior_states expects
ls = data['planetary_state_least_squares']
if 'state_vector' not in ls:
    ls['state_vector'] = {'r_au': ls['initial_state_ecliptic']['r_au'], 'v_au_day': ls['initial_state_ecliptic']['v_au_day']}
    (BASE/'orbit-state-posterior-tess-only-oracle.json').write_text(json.dumps(data, separators=(',',':'), allow_nan=False)+'\n')
    print('patched posterior file')

states_raw = cartesian_posterior_states(data, 60)
states = [('least_squares', None, states_raw[0])] + [(f'posterior_{i}', None, s) for i, s in enumerate(states_raw[1:])]
print('scanning', len(states), 'states')

cube_raw, rows = load_exposures('ztf-extended-validation/ztf-extended-stacks.npz','ztf-extended-validation/ztf-extended-validation-metrics.json', groups=['2023'])
cube, iv, mask = masked_local_inverse_variance(cube_raw, rows)
started=time.time()
results, scan_runtime = scan_posterior(cube, iv, rows, states, light_time=True, workers=8, planetary=True)
print('scan runtime', round(time.time()-started,1))
best = results[0]
finite_controls = [r['control_max_z'] for r in results if r.get('control_max_z') is not None]
scan = {
  'per_state_z': {r['state_name']: r['target'].get('z') for r in results},
  'scan_control_max_z': max(finite_controls) if finite_controls else None,
  'scan_control_median_z': float(np.median(finite_controls)) if finite_controls else None,
  'runtime_seconds': scan_runtime,
  'results_count': len(results),
  'state_results': results,
}
out = {
 'schema': 'ztf-oracle-tess-only-posterior-scan-v1-global-control-superseded',
 'strictness': 'posterior fit ONLY to the three blind TESS chain observations; scan of posterior-cloud orbit samples in real z2023zr archive cube',
 'state_count': len(states),
 'best': best,
 'scan_control_max_z': scan.get('scan_control_max_z'),
 'scan_control_median_z': scan.get('scan_control_median_z'),
 'top10': [ {'state_name': r['state_name'], 'z': r['target'].get('z')} for r in results[:10] ],
 'runtime_seconds': scan.get('runtime_seconds'),
 'limitations': 'controls are ring offsets around each candidate track; see production scan for full control ensemble',
}
bz = best['target']['z'] if best and best.get('target') else None
cm = scan.get('scan_control_max_z')
out['verdict'] = 'recovered' if (bz is not None and cm is not None and bz > cm) else 'not_recovered'
Path('artifacts/ztf-oracle-tess-only-posterior-scan-global-control.json').write_text(json.dumps(json_ready(out), indent=2, allow_nan=True))
print('VERDICT:', out['verdict'], 'best z', bz, 'control max', cm)
