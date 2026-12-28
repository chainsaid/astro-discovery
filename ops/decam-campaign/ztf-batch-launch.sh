#!/bin/bash
cd /home/ubuntu/repos/astro-discovery/experiments/tess-tno2-sector19
for s in 0 1 2 3 4 5 6 7; do
  pgrep -f "shard $s --shards" > /dev/null && continue
  setsid nohup /home/ubuntu/repos/astro-discovery/.venv/bin/python round6_ztf_batch_driver.py --shard $s --shards 8 >> round6-ztf-batch-shard$s.log 2>&1 &
done
