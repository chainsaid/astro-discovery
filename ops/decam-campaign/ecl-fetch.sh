#!/bin/bash
# usage: ecl-fetch.sh <night YYYYMMDD> <filter>
NIGHT=$1
FILT=$2
OUT=/home/ubuntu/hunt-ecl-${NIGHT}-${FILT}
mkdir -p $OUT
cd /home/ubuntu/repos/astro-discovery/experiments/decam-adapter
for s in 0 1 2; do
  pgrep -f "ecl.*shard $s" >/dev/null && continue
  setsid nohup ~/venvs/decatenv/bin/python fetch_cutout_series.py 207.91 -11.47 --night ${NIGHT:0:4}-${NIGHT:4:2}-${NIGHT:6:2} --filter $FILT --epochs 20 --min-exptime 20 --full-ccd --multi-ccd --max-chip-dist 0.45 --size 512 --shard $s --shards 3 --out $OUT >> /home/ubuntu/fetch-logs/ecl-${NIGHT}-${FILT}-shard$s.log 2>&1 &
done
