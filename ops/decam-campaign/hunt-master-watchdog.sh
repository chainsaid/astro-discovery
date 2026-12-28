#!/bin/bash
# clear stale scan markers older than 30min (scans never outlive a restart)
find /home/ubuntu/hunt-* -maxdepth 2 -name scan-in-progress -mmin +30 -delete 2>/dev/null
# keep scan driver alive
if ! pgrep -f "general-scan-driv" > /dev/null; then
  nohup /home/ubuntu/bin/general-scan-driver.sh >/dev/null 2>&1 &
fi
# mosaic campaign: relaunch fetchers for nights short of 14 epochs per chip
# (count a reference chip; fetcher is resumable and per-chip cached)
for night in 20191203 20191204 20191205; do
  out=/home/ubuntu/hunt-mc1-${night}-g
  n=$(ls $out/N6/cutout-*.npz 2>/dev/null | wc -l)
  # download complete for the night once scan products exist or 14 frames in ref chip
  if [ "$n" -lt 14 ] && ! pgrep -f "multi-ccd" > /dev/null; then
    nohup /home/ubuntu/bin/mc1-fetch.sh $night >/dev/null 2>&1 &
  fi
done
# mosaic cross-night linking whenever 2+ nights have scan products
/home/ubuntu/repos/astro-discovery/.venv/bin/python /home/ubuntu/bin/mosaic-linker.py >> /home/ubuntu/mosaic-linker.log 2>&1


