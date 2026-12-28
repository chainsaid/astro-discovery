#!/bin/bash
cd /home/ubuntu/repos/astro-discovery/experiments/decam-adapter
NIGHT=$1
OUT=/home/ubuntu/hunt-mc1-${NIGHT}-g
mkdir -p $OUT
for s in 0 1 2; do
  pgrep -f "mc1.*shard $s" >/dev/null && continue
  # skip if this shard's log shows completion recently and no new frames needed
  setsid nohup ~/venvs/decatenv/bin/python fetch_cutout_series.py 53.2 -28.1 --night ${NIGHT:0:4}-${NIGHT:4:2}-${NIGHT:6:2} --filter g --epochs 14 --min-exptime 20 --full-ccd --multi-ccd --max-chip-dist 0.45 --size 512 --shard $s --shards 3 --out $OUT >> /home/ubuntu/fetch-logs/mc1-${NIGHT}-shard$s.log 2>&1 &
done
