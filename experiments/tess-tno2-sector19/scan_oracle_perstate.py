import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, '.')
from orbit_fit import json_ready
from orbit_ephemeris import cartesian_posterior_states
from ztf_cross_filter_check import masked_local_inverse_variance
from ztf_posterior_scan import load_exposures, scan_posterior

data = json.loads(Path('orbit-state-posterior-tess-only-oracle.json').read_text())
states_raw = cartesian_posterior_states(data, 60)
states = [('least_squares', None, states_raw[0])] + [(f'posterior_{i}', None, s) for i, s in enumerate(states_raw[1:])]
cube_raw, rows = load_exposures('ztf-extended-validation/ztf-extended-stacks.npz','ztf-extended-validation/ztf-extended-validation-metrics.json', groups=['2023'])
cube, iv, mask = masked_local_inverse_variance(cube_raw, rows)
results, runtime = scan_posterior(cube, iv, rows, states, light_time=True, workers=8, planetary=True)

per_state = []
for r in results:
    t = r['target'].get('z')
    cm = r.get('control_max_z')
    per_state.append({
        'state_name': r['state_name'],
        'target_z': t,
        'control_max_z': cm,
        'margin': (t - cm) if (t is not None and cm is not None) else None,
        'mean_abs_shift_pixel': r.get('mean_abs_dx_pixel'),
    })
exceed = [p for p in per_state if p['margin'] is not None and p['margin'] > 0]
global_control = max((p['control_max_z'] for p in per_state if p['control_max_z'] is not None), default=None)
best = max((p for p in per_state if p['target_z'] is not None), key=lambda p: p['target_z'], default=None)
out = {
 'schema': 'ztf-oracle-tess-only-posterior-scan-v2-perstate',
 'strictness': 'posterior fit ONLY to three blind TESS chain observations; posterior-cloud scan of real z2023zr cube',
 'state_count': len(states),
 'best_state': best,
 'global_control_max_z': global_control,
 'states_exceeding_own_controls': len(exceed),
 'exceeding_states': sorted(exceed, key=lambda p: -p['margin'])[:8],
 'z_distribution': {
   'median': float(np.median([p['target_z'] for p in per_state if p['target_z'] is not None])),
   'max': best['target_z'] if best else None,
 },
 'production_reference': {'joint_posterior_z': 8.77, 'joint_control_max': 6.95},
 'runtime_seconds': runtime,
}
out['verdict'] = 'recovered' if exceed and best and best['target_z'] > 5.0 else 'not_recovered'
Path('artifacts/ztf-oracle-tess-only-posterior-scan.json').write_text(json.dumps(json_ready(out), indent=2, allow_nan=True))
print('verdict:', out['verdict'])
print('states exceeding own controls:', len(exceed), '/', len(per_state))
if best: print('best:', best['state_name'], 'z', round(best['target_z'],2), 'own-control', round(best['control_max_z'],2) if best['control_max_z'] else None, 'margin', round(best['margin'],2) if best['margin'] else None)
print('global control max:', round(global_control,2) if global_control else None)
