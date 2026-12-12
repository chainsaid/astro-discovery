"""Content manifests for experiment artifacts."""
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def artifact_info(path, root=Path(".")):
    path = Path(path)
    root = Path(root)
    full = root / path
    return {
        "path": str(path),
        "sha256": sha256_file(full),
        "bytes": int(full.stat().st_size),
    }


def git_state(repo_root=Path(__file__).resolve().parents[2]):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo_root), *args], text=True).strip()
    try:
        return {
            "commit": git("rev-parse", "HEAD"),
            "branch": git("branch", "--show-current"),
            "dirty": bool(git("status", "--short")),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "branch": None, "dirty": None}


def environment_summary():
    versions = {"python": sys.version.split()[0], "platform": platform.platform()}
    for package in ("numpy", "scipy", "astropy", "emcee", "cupy"):
        try:
            module = __import__(package)
            versions[package] = getattr(module, "__version__", "unknown")
        except ImportError:
            versions[package] = None
    return versions


def write_manifest(path, stages, artifacts, root=Path("."), notes=None):
    root = Path(root)
    payload = {
        "schema": "tno2-run-manifest-v1",
        "git": git_state(),
        "environment": environment_summary(),
        "stages": stages,
        "artifacts": [artifact_info(path, root=root) for path in artifacts],
        "notes": notes or [],
    }
    path = Path(path)
    path.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    return payload
