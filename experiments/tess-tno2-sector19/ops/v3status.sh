#!/bin/bash
cd /home/ubuntu/repos/astro-discovery/experiments/tess-tno2-sector19/mining-runs/powered-pilot-v3
clean=$(python3 - <<'PY'
import json,glob
done=0
for p in glob.glob('campaign-newfields/field-*/campaign-outcome.json'):
    try: d=json.load(open(p))
    except Exception: continue
    eps={e.get('status') for e in d.get('epoch_campaigns',[])}
    cos={c.get('status') for c in d.get('candidate_outcomes',[])}
    if not ((eps|cos) & {'internal_error','batch_error'}): done+=1
print(done)
PY
)
echo "v3bfiles:$(ls campaign-newfields/field-*/campaign-outcome.json 2>/dev/null|wc -l)/44 clean:$clean free:$(df -BG --output=avail /|tail -1|tr -d ' G') drv:$(ps aux|grep -c '[m]ining_pilot_v3b') 429recent:$(grep -l '429' campaign-newfields/field-*/batch-*.log 2>/dev/null | xargs -r ls -t 2>/dev/null | head -1 | xargs -r stat -c %y 2>/dev/null | cut -c1-16)"
