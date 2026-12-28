#!/bin/bash
done_count=$(ls /home/ubuntu/repos/astro-discovery/experiments/tess-tno2-sector19/artifacts/round6-ztf/ztf-confirm-*.json 2>/dev/null | wc -l)
n=$(pgrep -fc batch_driver)
if [ "$n" -lt 6 ] && [ "$done_count" -lt 610 ]; then
  bash /home/ubuntu/bin/ztf-batch-launch.sh
fi
