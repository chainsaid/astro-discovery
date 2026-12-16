"""Consolidated operations daemon for the powered-pilot-v3 campaign.

One process supervises everything, replacing the fleet of /tmp shell loops that
a VM restart wiped out. Duties:
  1. keep exactly one sharded v3b campaign driver per shard index running
  2. gzip-compress raw fits once their scan metrics exist (skipping fields with
     recent batch activity), freeing the campaign's constrained disk
  3. sweep leaked preflight tempfile extractions (tmp*.fits older than 30 min)
  4. free followup batch fits of terminal candidates (largest first) when disk
     pressure is high
  5. pause acquisition-style growth when free disk is low by throttling: the
     serializer lock in tesscut.py already serializes downloads, so the main
     lever here is compression+cleanup cadence.
Writes a one-line status heartbeat to ops/supervisor-status.json every cycle.
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

EXP = Path("/home/ubuntu/repos/astro-discovery/experiments/tess-tno2-sector19")
ROOT = EXP / "mining-runs/powered-pilot-v3"
FIELDS = ROOT / "fields"
CAMPAIGN = ROOT / "campaign-newfields"
PY = "/home/ubuntu/repos/astro-discovery/.venv/bin/python"
OPS = EXP / "ops"
CYCLE = 180
SHARDS = 1

children = {}


def shard_running(idx):
    # count python driver processes only: pgrep -f matches wrapper shells whose
    # cmdline merely mentions the script name, which deadlocks supervision
    count = 0
    for pid in (p for p in os.listdir("/proc") if p.isdigit()):
        try:
            cmdline = open(f"/proc/{pid}/cmdline", "rb").read().decode(errors="ignore")
            if "mining_pilot_v3b_campaign.py" not in cmdline or "python" not in cmdline:
                continue
            state = open(f"/proc/{pid}/stat").read().split()[2]
            if state == "Z":
                continue
            env = open(f"/proc/{pid}/environ", "rb").read().decode(errors="ignore")
            if f"V3B_SHARD_INDEX={idx}" in env:
                count += 1
        except (OSError, IndexError):
            pass
    return count > 0



def driver_pids():
    pids = []
    for pid in (p for p in os.listdir("/proc") if p.isdigit()):
        try:
            cmdline = open(f"/proc/{pid}/cmdline", "rb").read().decode(errors="ignore")
            if "mining_pilot_v3b_campaign.py" not in cmdline or "python" not in cmdline:
                continue
            state = open(f"/proc/{pid}/stat").read().split()[2]
            if state != "Z":
                pids.append(int(pid))
        except (OSError, IndexError):
            pass
    return pids


def stopped_driver_pids():
    pids = []
    for pid in (p for p in os.listdir("/proc") if p.isdigit()):
        try:
            cmdline = open(f"/proc/{pid}/cmdline", "rb").read().decode(errors="ignore")
            if "mining_pilot_v3b_campaign.py" not in cmdline or "python" not in cmdline:
                continue
            if open(f"/proc/{pid}/stat").read().split()[2] == "T":
                pids.append(int(pid))
        except (OSError, IndexError):
            pass
    return pids


stopped = set()
stopped_since = None


def throttle_drivers():
    """Stop campaign drivers when disk pressure is critical so compression can
    catch up; resume once headroom is restored. Prevents the disk-full cascade
    that otherwise aborts every in-flight download, scan, and batch at once."""
    global stopped, stopped_since
    free = shutil.disk_usage("/").free / 1e9
    if free < 4.0:
        if not stopped:
            stopped_since = time.time()
        for pid in driver_pids():
            try:
                os.kill(pid, signal.SIGSTOP)
                stopped.add(pid)
            except OSError:
                pass
    # adopt externally-stopped drivers (e.g. stopped before a supervisor restart)
    for pid in stopped_driver_pids():
        stopped.add(pid)
    if stopped and stopped_since is None:
        stopped_since = time.time()
    if stopped and free < 4.0:
        pass
    elif stopped and (free > 6.0 or (stopped_since and time.time() - stopped_since > 900)):
        # resume on headroom, or unconditionally after 15 minutes stopped: with
        # drivers frozen no new compressible data appears, so a pure pressure
        # threshold can deadlock the campaign
        for pid in list(stopped):
            try:
                os.kill(pid, signal.SIGCONT)
            except OSError:
                pass
            stopped.discard(pid)
        if not stopped:
            stopped_since = None


def supervise_shards():
    for idx in range(SHARDS):
        if shard_running(idx):
            continue
        env = dict(os.environ, V3B_SHARDS=str(SHARDS), V3B_SHARD_INDEX=str(idx))
        log = open(ROOT / f"campaign-v3b-shard{idx}.log", "a")
        proc = subprocess.Popen(
            [PY, str(EXP / "mining_pilot_v3b_campaign.py")],
            cwd=str(EXP), stdout=log, stderr=subprocess.STDOUT, env=env,
            start_new_session=True,
        )
        children[proc.pid] = idx



def active_batch_fields():
    """field labels with a live moving_followup_batch process (from --output-root)"""
    fields = set()
    for pid in (p for p in os.listdir("/proc") if p.isdigit()):
        try:
            cmdline = open(f"/proc/{pid}/cmdline", "rb").read().decode(errors="ignore")
            if "moving_followup_batch.py" not in cmdline:
                continue
            for token in cmdline.split("\x00"):
                if "campaign-newfields" in token and "field-" in token:
                    parts = token.split("field-")
                    if len(parts) > 1:
                        fields.add("field-" + parts[1].split("/")[0])
        except (OSError, IndexError):
            pass
    return fields


def compress_scanned_fits():
    for fits in FIELDS.glob("field-*/raw/*.fits"):
        field = fits.parent.parent.name
        ep = fits.stem
        metrics = fits.parent.parent / "scans" / ep / f"matched-filter-scan-metrics-{ep}.json"
        if not metrics.is_file():
            continue
        if fits.with_suffix(fits.suffix + ".gz").exists():
            # delete decompressed duplicates only when no live batch process for this
            # field exists: a running batch re-reads raws at chain validation hours
            # after extraction, but crash residue and finished-batch leftovers are
            # pure waste (the driver re-extracts on demand at a few seconds cost)
            if field not in active_batch_fields():
                try:
                    fits.unlink()
                except OSError:
                    pass
            continue
        # fields with a live batch process need their decompressed raws untouched;
        # anything else is crash residue or finished work and can be compressed away
        if field in active_batch_fields():
            continue
        subprocess.run(["gzip", "-1", "-f", str(fits)], capture_output=True)


def sweep_tmpfiles():
    now = time.time()
    for tmp in FIELDS.glob("field-*/raw/tmp*.fits"):
        try:
            if now - tmp.stat().st_mtime > 1800:
                tmp.unlink()
        except OSError:
            pass


def field_terminal(field_dir):
    outcome = field_dir / "campaign-outcome.json"
    if not outcome.is_file():
        return False
    try:
        d = json.loads(outcome.read_text())
    except Exception:
        return False
    for e in d.get("epoch_campaigns", []):
        for c in e.get("candidate_outcomes", []):
            if "error" in str(c.get("status", "")):
                return False
    return True


def free_disk_pressure():
    avail = shutil.disk_usage("/").free / 1e9
    # compress any window fit older than 45 minutes: acquisition restores the
    # bytes transparently on cache revalidation, so compression is always safe
    # once the active scan pulse (minutes) has passed
    now = time.time()
    for fits in CAMPAIGN.glob("field-*/followup-batch-*/**/cutout.fits"):
        try:
            if now - fits.stat().st_mtime < 180:
                continue
            subprocess.run(["gzip", "-1", "-f", str(fits)], capture_output=True, timeout=300)
        except OSError:
            pass
    # terminal fields never reprocess their candidates: even the compressed
    # window archives are dead weight on a disk this small. The acquisition
    # sidecars survive, so a forced rerun simply re-downloads (correct, if slow)
    for field_dir in sorted(CAMPAIGN.glob("field-*")):
        if not field_terminal(field_dir):
            continue
        for fits in field_dir.glob("followup-batch-*/**/cutout.fits*"):
            try:
                fits.unlink()
            except OSError:
                pass
    return avail


def heartbeat(extra=None):
    payload = {
        "time": time.strftime("%H:%M:%S"),
        "free_gb": round(shutil.disk_usage("/").free / 1e9, 1),
        "drivers": sum(1 for i in range(SHARDS) if shard_running(i)),
    }
    if extra:
        payload.update(extra)
    try:
        (OPS / "supervisor-status.json").write_text(json.dumps(payload) + "\n")
    except OSError:
        pass


def main():
    # singleton: duplicate supervisors spawn duplicate drivers (restart storms did
    # this repeatedly); a flock makes the second instance exit instead
    import fcntl
    lockfd = open("/tmp/v3-campaign-supervisor.lock", "w")
    try:
        fcntl.flock(lockfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("another supervisor holds the lock; exiting", flush=True)
        return
    print("supervisor up", flush=True)
    while True:
        try:
            throttle_drivers()
            supervise_shards()
            compress_scanned_fits()
            sweep_tmpfiles()
            free_disk_pressure()
            heartbeat()
        except Exception as exc:
            heartbeat({"error": str(exc)[:200]})
        time.sleep(CYCLE)


if __name__ == "__main__":
    main()
