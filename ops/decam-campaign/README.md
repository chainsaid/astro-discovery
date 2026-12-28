# DECam campaign operational scripts

These scripts run the unattended hunting campaign on the session machine.
They are operational infrastructure, not science code — the science lives in
experiments/decam-adapter/ and astro_discovery/. They are version-controlled
because the session environment is ephemeral (lesson: anything not in the repo
can vanish with the machine).

- `xf-fetch.sh` — X1-field z-band mosaic downloader wrapper (3 shards/night)
- `ecl-fetch.sh`, `mc1-fetch.sh`, `fetch-retry.sh` — same pattern for other fields
- `general-scan-driver.sh` — scan scheduler: scans any chip-series with 6+
  frames, 2-way GPU concurrency, scan-then-delete with frame preservation
  for chips that produce UNKNOWN hits (lesson 36: verify preservation works)
- `hunt-master-watchdog.sh` — cron watchdog (*/5): revives driver/fetchers,
  cleans stale scan-in-progress markers
- `mosaic-linker.py` — cross-night linking of per-chip scan hits with
  velocity self-consistency veto
- `rebuild-mc-indexes.py` — rebuilds per-chip series indexes after partial downloads
- `ztf-batch-launch.sh`, `ztf-batch-watchdog.sh` — ZTF confirmation batch ops
- `restart-scan-driver.sh` — pidfile-safe driver restart (pkill self-match lesson)

Conventions: frames are scan-then-deleted to keep disk bounded; bulk downloads
are deleted after chip extraction; scan-in-progress markers gate re-entry and
are auto-cleaned when stale (>20-30min).
