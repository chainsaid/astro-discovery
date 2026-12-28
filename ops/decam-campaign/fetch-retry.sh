#!/bin/bash
# usage: fetch-retry.sh <ra> <dec> <night> <filter> <epochs> <outdir>
RA=$1; DEC=$2; NIGHT=$3; FILT=$4; EP=$5; OUT=$6
cd /home/ubuntu/repos/astro-discovery/experiments/decam-adapter
for i in $(seq 1 60); do
  ~/venvs/decatenv/bin/python fetch_cutout_series.py $RA $DEC --night $NIGHT --filter $FILT --epochs $EP --min-exptime 20 --full-ccd --size 512 --out $OUT >> /home/ubuntu/fetch-logs/fetch-retry-$NIGHT$FILT.log 2>&1
  rc=$?
  n=$(ls $OUT/cutout-*.npz 2>/dev/null | wc -l)
  echo "round $i rc=$rc have=$n $(date +%H:%M)" >> /home/ubuntu/fetch-logs/fetch-retry-status.log
  [ "$n" -ge "$EP" ] && break
  [ $rc -eq 0 ] && [ "$n" -gt 0 ] && break
  sleep 90
done
