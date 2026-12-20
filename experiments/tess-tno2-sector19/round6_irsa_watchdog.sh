#!/bin/bash
# Keep round-6 ZTF confirmation shards alive: probe IRSA, validate once, relaunch dead shards.
cd /home/ubuntu/repos/astro-discovery/experiments/tess-tno2-sector19
mkdir -p artifacts/round6-ztf
# campaign complete? (610 targets; count outcomes+unplannable)
n=$(ls artifacts/round6-ztf/ztf-confirm-*.json artifacts/round6-ztf/*.unplannable 2>/dev/null | wc -l)
if [ "$n" -ge 610 ]; then echo "$(date -u +%FT%TZ) campaign complete, watchdog idle" >> round6-irsa-watchdog.log; exit 0; fi
# shards alive? then nothing to do
pgrep -f round6_ztf_batch_driver > /dev/null && exit 0
# avoid overlapping validation runs
pgrep -f ztf_confirmation_scan > /dev/null && exit 0
code=$(timeout 15 curl -s -o /dev/null -w '%{http_code}' --max-time 12 'https://irsa.ipac.caltech.edu/TAP/sync?REQUEST=doQuery&lang=ADQL&QUERY=SELECT+TOP+1+obsjd+FROM+ztf.ztf_current_meta_sci' 2>/dev/null)
echo "$(date -u +%FT%TZ) irsa probe: $code" >> round6-irsa-watchdog.log
[ "$code" = "000" ] || [ -z "$code" ] && exit 0
# IRSA reachable: ensure the validation candidate's plan exists (normally built by
# the driver; on a fresh checkout the watchdog would otherwise deadlock)
if [ ! -f artifacts/round6-ztf/plans/field-002-s44-r1/moving-followup-response-plan.json ]; then
  PYTHONPATH=/home/ubuntu/repos/astro-discovery ../../.venv/bin/python -c "
import sys; sys.path.insert(0, '.')
from round6_ztf_batch_driver import harvest, build_inputs
targets = sorted(harvest(), key=lambda t: f"{t['field']}-s{t['sector']}-r{t['rank']}")
build_inputs(targets[0])
" >> round6-irsa-watchdog.log 2>&1
fi
# validate once if needed
if [ ! -f artifacts/round6-ztf/ztf-confirm-field-002-s44-r1.json ]; then
  timeout 1800 env PYTHONPATH=/home/ubuntu/repos/astro-discovery ../../.venv/bin/python ztf_confirmation_scan.py \
    --plan artifacts/round6-ztf/plans/field-002-s44-r1/moving-followup-response-plan.json \
    --metrics mining-runs/round5-campaign-100deg2/field-002-run/fields/field-002/scans/s44/matched-filter-scan-metrics-s44.json \
    --sector 44 --field field-002 --out artifacts/round6-ztf/ztf-confirm-field-002-s44-r1.json \
    >> round6-validation.log 2>&1
fi
if [ -f artifacts/round6-ztf/ztf-confirm-field-002-s44-r1.json ]; then
  for s in 0 1; do
    PYTHONPATH=/home/ubuntu/repos/astro-discovery nohup ../../.venv/bin/python round6_ztf_batch_driver.py --shard $s --shards 2 >> round6-ztf-shard$s.log 2>&1 &
  done
  echo "$(date -u +%FT%TZ) SHARDS (RE)LAUNCHED" >> round6-irsa-watchdog.log
else
  echo "$(date -u +%FT%TZ) validation candidate failed; not launching" >> round6-irsa-watchdog.log
fi
