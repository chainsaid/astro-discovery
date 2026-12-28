#!/bin/bash
# General scan driver: scan any hunt-*/dense-* series dir once it has 6+ frames
# and no scan-results yet. GPU-aware serialization. Loops forever.
exec 9>/home/ubuntu/.scan-driver.lock
flock -n 9 || exit 0
echo $$ > /home/ubuntu/.scan-driver.pid
cd /home/ubuntu/repos/astro-discovery/experiments/decam-adapter
while true; do
    # mosaic chip dirs: keep series-index fresh (shard finish times race)
  for mdir in /home/ubuntu/hunt-m*/ /home/ubuntu/hunt-xf1-*/; do
    pgrep -f "multi-ccd.*$(basename $mdir)" > /dev/null && continue
    python3 /home/ubuntu/bin/rebuild-mc-indexes.py "$mdir" >> /home/ubuntu/mc-index.log 2>&1
  done
  for dir in /home/ubuntu/hunt-x*/*/ /home/ubuntu/hunt-e*/*/ /home/ubuntu/hunt-m*/*/ /home/ubuntu/hunt-*/ /home/ubuntu/dense-*/; do
    dir=${dir%/}
    [ -f "$dir/scan-results.npz" ] && continue
    [ -f "$dir/scan-in-progress" ] && continue
    n=$(ls $dir/cutout-*.npz 2>/dev/null | wc -l)
    [ "$n" -lt 6 ] && continue
    if find $dir -name 'cutout-*.npz' -mmin -3 | grep -q .; then continue; fi
    if pgrep -f "fetch_cutout_series.*$(basename $dir)" > /dev/null; then continue; fi
    # two-way concurrency: a scan uses ~1-2GB at peak on the T4 (15GB) and
    # much of the pipeline time is CPU cube-building — overlap two series
    while true; do
      npc=$(pgrep -fc 'night_pipelin[e]' 2>/dev/null | head -1); npc=${npc:-0}
      [ "$npc" -lt 2 ] && break
      sleep 30
    done
    while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 6000 ]; do sleep 60; done
    touch "$dir/scan-in-progress"
    echo "scanning $dir $(date)" >> /home/ubuntu/general-scan-driver.log
    ( /home/ubuntu/repos/astro-discovery/.venv/bin/python night_pipeline.py "$dir" >> /home/ubuntu/scan-$(basename $dir).log 2>&1
      echo "$(basename $dir) scan exit $? $(date)" >> /home/ubuntu/general-scan-driver.log
      rm -f "$dir/scan-in-progress"
      if [ ! -f "$dir/scan-results.npz" ]; then
        echo "scan FAILED - frames preserved $dir $(date)" >> /home/ubuntu/general-scan-driver.log
      else
      case "$dir" in
        /home/ubuntu/hunt-m*/* | /home/ubuntu/hunt-e*/* | /home/ubuntu/hunt-x*/*)
          keep=0
          if [ -f "$dir/triage-results.json" ]; then
            keep=$(python3 -c "
import json
try:
    tr = json.load(open('$dir/triage-results.json'))
    rows = tr if isinstance(tr, list) else tr.get('rows', tr.get('results', []))
    print(1 if any(r.get('verdict') not in ('STATIC_ARTIFACT','KNOWN') for r in rows) else 0)
except Exception:
    print(0)
" 2>/dev/null)
          fi
          if [ "$keep" = "1" ]; then
            rm -f "$dir"/residual-cube.npz
            echo "kept-frames(unknown-hits) $dir $(date)" >> /home/ubuntu/general-scan-driver.log
          else
            rm -f "$dir"/residual-cube.npz "$dir"/cutout-*.npz
            echo "cleaned $dir $(date)" >> /home/ubuntu/general-scan-driver.log
          fi
          ;;
      esac
      fi ) &
    echo "$(basename $dir) scan launched $(date)" >> /home/ubuntu/general-scan-driver.log

  done
  sleep 300
done
