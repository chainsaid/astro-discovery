#!/bin/bash
# sync lightweight campaign science products into the repo and commit.
# frames/cubes stay on local disk (reproducible); json products are the science.
DEST=/home/ubuntu/repos/astro-discovery/campaign-results
mkdir -p $DEST
for f in /home/ubuntu/hunt-xf1-*/*/scan-hits.json /home/ubuntu/hunt-xf1-*/*/triage-results.json /home/ubuntu/hunt-xf1-*/*/final-triage.json /home/ubuntu/mosaic-links/*.json; do
  [ -f "$f" ] || continue
  rel=$(echo "$f" | sed 's|/home/ubuntu/||; s|/|__|g')
  cp -n "$f" "$DEST/$rel" 2>/dev/null || cp "$f" "$DEST/$rel"
done
python3 /home/ubuntu/bin/campaign-status.py >/dev/null 2>&1
cd /home/ubuntu/repos/astro-discovery || exit 0
git add campaign-results ops docs experiments 2>/dev/null
if ! git diff --cached --quiet 2>/dev/null; then
  git commit -q -m "campaign results sync $(date -u +%Y-%m-%dT%H:%M)" 2>/dev/null
  git push -q 2>/dev/null
  echo "synced $(date)" >> /home/ubuntu/results-sync.log
fi
