#!/bin/bash
# usage: xf-fetch.sh <night YYYY-MM-DD> <filter>
NIGHT=$1
FILT=$2
KEY=$(echo $NIGHT | tr -d -)
OUT=/home/ubuntu/hunt-xf1-${KEY}-${FILT}
mkdir -p $OUT
cd /home/ubuntu/repos/astro-discovery/experiments/decam-adapter
for s in 0 1 2; do
  pgrep -f "hunt-xf1-${KEY}.*shard $s" >/dev/null && continue
  setsid nohup ~/venvs/decatenv/bin/python fetch_cutout_series.py 36.45 -4.6 --night $NIGHT --filter $FILT --epochs 33 --min-exptime 60 --full-ccd --multi-ccd --max-chip-dist 0.9 --size 512 --shard $s --shards 3 --out $OUT >> /home/ubuntu/fetch-logs/xf1-${KEY}-${FILT}-shard$s.log 2>&1 &
done
