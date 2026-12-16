"""Execution helpers for planned moving-followup windows.

This module orchestrates deterministic TESScut acquisition and scan execution.
It deliberately does not know which candidate is the benchmark object; every
window is acquired/scanned from the truth-free followup plan.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compact_write(payload, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
    tmp.replace(path)


def window_directory(output_root, epoch_label, window_index):
    return Path(output_root) / f"{epoch_label}-window{int(window_index)}"


def normalize_cutout_shape(size_px):
    if isinstance(size_px, (int, float)):
        return [int(size_px), int(size_px)]
    if len(size_px) != 2:
        raise ValueError("rectangular TESScut size must be (height, width)")
    return [int(size_px[0]), int(size_px[1])]


def epoch_cutout_shape(epoch):
    if "cutout_width_px" in epoch and "cutout_height_px" in epoch:
        return [int(epoch["cutout_height_px"]), int(epoch["cutout_width_px"])]
    return normalize_cutout_shape(epoch["cutout_size_px"])


def acquisition_inputs(window, epoch_label, size_px):
    return {
        "ra_deg": float(window["center_ra_deg"]),
        "dec_deg": float(window["center_dec_deg"]),
        "size_px": normalize_cutout_shape(size_px),
        "epoch_label": epoch_label,
        "window_index": int(window["window_index"]),
    }


def scan_command(script_path, python_executable, fits_path, workdir, output_dir, extra_args=None):
    command = [
        str(python_executable),
        str(script_path),
        str(fits_path),
        "--gaia-cache",
        str(Path(workdir) / "gaia-cache.ecsv"),
        "--residual-cache",
        str(Path(workdir) / "gaia-residual-cache.npz"),
        "--ephemeris-cache",
        str(Path(workdir) / "tess-ephemeris-cache"),
        "--out",
        str(output_dir),
        "--metrics-name",
        "matched-filter-scan-metrics.json",
    ]
    command.extend(extra_args or [])
    return command


def write_acquisition_sidecar(inputs, sector, fits_path, path):
    payload = {
        "artifact_type": "moving-followup-acquisition",
        "artifact_version": 1,
        "method": "moving-followup-execute",
        "inputs": {**inputs, "sector": int(sector)},
        "fits_sha256": sha256_file(fits_path),
        "fits_bytes": Path(fits_path).stat().st_size,
    }
    compact_write(payload, path)
    return payload


def comparable_acquisition_inputs(inputs):
    comparable = dict(inputs)
    comparable["size_px"] = normalize_cutout_shape(comparable["size_px"])
    return comparable


def acquisition_matches(sidecar_path, inputs, sector, fits_path):
    if not Path(sidecar_path).exists() or not Path(fits_path).exists():
        return False
    sidecar = json.loads(Path(sidecar_path).read_text())
    actual = sidecar.get("inputs") or {}
    expected = {**inputs, "sector": int(sector)}
    try:
        inputs_match = comparable_acquisition_inputs(actual) == comparable_acquisition_inputs(expected)
    except (KeyError, TypeError, ValueError):
        inputs_match = False
    return inputs_match and sidecar.get("fits_sha256") == sha256_file(fits_path)


class PlannedWindowCoverageError(ValueError):
    """Raised before acquisition when planned window centers leave target-sector coverage."""

    def __init__(self, missing_windows):
        self.missing_windows = list(missing_windows)
        labels = ",".join(
            f"{row['epoch_label']}-window{row['window_index']}" for row in self.missing_windows
        )
        super().__init__(f"planned moving-followup window centers outside target-sector coverage: {labels}")


def restore_compressed_cutout(fits_path):
    """The operations supervisor gzip-compresses cold window cutouts to keep the
    campaign disk viable; transparently decompress before cache validation so a
    compressed cache hit costs seconds of CPU instead of minutes of re-download."""
    fits_path = Path(fits_path)
    if fits_path.exists():
        return
    gz_path = fits_path.with_suffix(fits_path.suffix + ".gz")
    if not gz_path.exists():
        return
    import gzip  # noqa: PLC0415

    with gzip.open(gz_path, "rb") as src, open(fits_path, "wb") as dst:
        shutil.copyfileobj(src, dst, length=1024 * 1024)


def acquire_window(window, epoch_label, output_root, sector, size_px, available_sectors=None):
    workdir = window_directory(output_root, epoch_label, window["window_index"])
    workdir.mkdir(parents=True, exist_ok=True)
    fits_path = workdir / "cutout.fits"
    sidecar_path = workdir / "acquisition.json"
    restore_compressed_cutout(fits_path)
    inputs = acquisition_inputs(window, epoch_label, size_px)
    if not acquisition_matches(sidecar_path, inputs, sector, fits_path):
        if fits_path.exists():
            # stale cutout (e.g. plan refined by response-driven replanning): the plan
            # is the source of truth, so re-acquire rather than reuse or deadlock
            fits_path.unlink()
            gz = fits_path.with_name(fits_path.name + ".gz")
            if gz.exists():
                gz.unlink()
            if sidecar_path.exists():
                sidecar_path.unlink()
        from astro_discovery.mining.tesscut import acquire_tess_cutout  # noqa: PLC0415

        acquire_tess_cutout(
            inputs["ra_deg"], inputs["dec_deg"], tuple(inputs["size_px"]), sector, fits_path,
            available_sectors=available_sectors,
        )
        write_acquisition_sidecar(inputs, sector, fits_path, sidecar_path)
    sidecar = json.loads(sidecar_path.read_text())
    return {
        "epoch_label": epoch_label,
        "window_index": int(window["window_index"]),
        "fits_path": str(fits_path),
        "sidecar_path": str(sidecar_path),
        "fits_sha256": sidecar["fits_sha256"],
        "fits_bytes": sidecar["fits_bytes"],
        "inputs": sidecar["inputs"],
    }


def acquire_plan_windows(plan_artifact, output_root, sectors, workers=2):
    jobs = []
    for epoch_label, epoch in plan_artifact["epochs"].items():
        sector = sectors[epoch_label]
        for window in epoch["windows"]:
            jobs.append((epoch_label, epoch, window, sector))
    results = []
    with ThreadPoolExecutor(max_workers=int(workers)) as pool:
        futures = {
            pool.submit(
                acquire_window, window, epoch_label, output_root, sector, epoch_cutout_shape(epoch),
            ): (epoch_label, window)
            for epoch_label, epoch, window, sector in jobs
        }
        for future in as_completed(futures):
            results.append(future.result())
    return sorted(results, key=lambda row: (row["epoch_label"], row["window_index"]))


def scan_code_fingerprint(script_path):
    from astro_discovery.mining.planner import script_code_dependencies  # noqa: PLC0415

    script_path = Path(script_path).resolve()
    return [
        {"path": str(path.relative_to(script_path.parent)), "sha256": sha256_file(path)}
        for path in sorted(script_code_dependencies(script_path), key=str)
    ]


def write_scan_sidecar(script_path, fits_sha256, scan_args, metrics_path, path, code_fingerprint=None):
    payload = {
        "artifact_type": "moving-followup-scan-execution",
        "artifact_version": 1,
        "script_sha256": sha256_file(script_path),
        "code_fingerprint": code_fingerprint or scan_code_fingerprint(script_path),
        "fits_sha256": fits_sha256,
        "scan_args": list(scan_args or []),
        "scan_metrics_sha256": sha256_file(metrics_path),
    }
    compact_write(payload, path)
    return payload


def scan_execution_matches(sidecar_path, script_path, fits_sha256, scan_args, metrics_path):
    if not Path(sidecar_path).exists() or not Path(metrics_path).exists():
        return False
    sidecar = json.loads(Path(sidecar_path).read_text())
    return (
        sidecar.get("script_sha256") == sha256_file(script_path)
        and sidecar.get("code_fingerprint") == scan_code_fingerprint(script_path)
        and sidecar.get("fits_sha256") == fits_sha256
        and sidecar.get("scan_args") == list(scan_args or [])
        and sidecar.get("scan_metrics_sha256") == sha256_file(metrics_path)
    )


def run_scan(experiment_dir, acquisition, output_root, python_executable=None, extra_args=None):
    experiment_dir = Path(experiment_dir).resolve()
    output_root = Path(output_root).resolve()
    python_executable = python_executable or sys.executable
    workdir = window_directory(output_root, acquisition["epoch_label"], acquisition["window_index"])
    fits_path = Path(acquisition["fits_path"]).resolve()
    output_dir = workdir / "scan"
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "matched-filter-scan-metrics.json"
    script_path = experiment_dir / "matched_filter_scan.py"
    scan_sidecar_path = output_dir / "scan-execution.json"
    if metrics_path.exists() and not scan_execution_matches(
        scan_sidecar_path, script_path, acquisition["fits_sha256"], extra_args, metrics_path,
    ):
        raise RuntimeError(f"existing followup scan does not match current scan inputs/settings: {metrics_path}")
    if not metrics_path.exists():
        code_fingerprint_before = scan_code_fingerprint(script_path)
        command = scan_command(
            script_path, python_executable, fits_path, workdir, output_dir,
            extra_args=extra_args,
        )
        environment = dict(os.environ)
        environment.setdefault("OPENBLAS_NUM_THREADS", "1")
        environment.setdefault("OMP_NUM_THREADS", "1")
        environment.setdefault("MKL_NUM_THREADS", "1")
        completed = subprocess.run(
            command,
            cwd=experiment_dir,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        (workdir / "scan.stdout.log").write_text(completed.stdout)
        (workdir / "scan.stderr.log").write_text(completed.stderr)
        if completed.returncode != 0:
            raise RuntimeError(f"moving-followup scan failed for {workdir}; see scan.stderr.log")
        if scan_code_fingerprint(script_path) != code_fingerprint_before:
            raise RuntimeError(f"scan code changed while scanning {workdir}; not recording provenance")
        write_scan_sidecar(
            script_path, acquisition["fits_sha256"], extra_args, metrics_path, scan_sidecar_path,
            code_fingerprint=code_fingerprint_before,
        )
    metrics = json.loads(metrics_path.read_text())
    if metrics.get("fits_sha256") != acquisition["fits_sha256"]:
        raise RuntimeError(f"moving-followup scan metrics do not match acquisition FITS bytes: {metrics_path}")
    return {
        "epoch_label": acquisition["epoch_label"],
        "window_index": acquisition["window_index"],
        "scan_metrics_path": str(metrics_path),
        "scan_metrics_sha256": sha256_file(metrics_path),
        "fits_sha256": acquisition["fits_sha256"],
        "epsf_solver": metrics.get("epsf_solver"),
        "consistency_filtered_count": int(metrics.get("post_selection_consistency_filtered_count", 0)),
    }


def run_scans(experiment_dir, acquisitions, output_root, workers=1, python_executable=None, extra_args=None):
    results = []
    with ThreadPoolExecutor(max_workers=int(workers)) as pool:
        futures = {
            pool.submit(run_scan, experiment_dir, acquisition, output_root, python_executable, extra_args): acquisition
            for acquisition in acquisitions
        }
        for future in as_completed(futures):
            results.append(future.result())
    return sorted(results, key=lambda row: (row["epoch_label"], row["window_index"]))


def write_execution_manifest(plan_sha256, output_root, acquisitions, scans, scan_args, path):
    manifest = {
        "artifact_type": "moving-followup-execution",
        "artifact_version": 1,
        "plan_sha256": plan_sha256,
        "output_root": str(output_root),
        "scan_args": list(scan_args or []),
        "acquisitions": acquisitions,
        "scans": scans,
    }
    compact_write(manifest, path)
    return manifest


def parse_sectors(values):
    sectors = {}
    for value in values:
        label, sector = value.split("=", 1)
        sectors[label] = int(sector)
    return sectors


def precheck_plan_window_coverage(plan, sectors, output_root, coverage_query=None):
    """Validate uncached window-center sector coverage before any new download.

    Center coverage is an availability gate, not a completeness model: partial
    TESScut edges are still handled by the downstream scan.  Already cached
    acquisitions do not require another network query.
    """
    if coverage_query is None:
        from astro_discovery.mining.tesscut import tesscut_available_sectors as coverage_query  # noqa: PLC0415
    output_root = Path(output_root).resolve()
    availability = {}
    missing = []
    for epoch_label, epoch in sorted(plan["epochs"].items()):
        sector = int(sectors[epoch_label])
        shape = epoch_cutout_shape(epoch)
        for window in epoch["windows"]:
            inputs = acquisition_inputs(window, epoch_label, shape)
            workdir = window_directory(output_root, epoch_label, window["window_index"])
            if acquisition_matches(workdir / "acquisition.json", inputs, sector, workdir / "cutout.fits"):
                continue
            key = (sector, round(inputs["ra_deg"], 8), round(inputs["dec_deg"], 8))
            if key not in availability:
                availability[key] = sorted({int(row) for row in coverage_query(inputs["ra_deg"], inputs["dec_deg"])})
            if sector not in availability[key]:
                missing.append({
                    "epoch_label": epoch_label,
                    "window_index": int(window["window_index"]),
                    "sector": sector,
                    "center_ra_deg": inputs["ra_deg"],
                    "center_dec_deg": inputs["dec_deg"],
                    "available_sectors": availability[key],
                })
    if missing:
        raise PlannedWindowCoverageError(missing)
    return availability


def execute_plan(plan_path, output_root, sectors, acquire_workers=2, scan_workers=1, python_executable=None,
                 scan_args=None, experiment_dir=None, scan_windows=True, manifest_path=None,
                 precheck_coverage=False):
    plan_path = Path(plan_path).resolve()
    output_root = Path(output_root).resolve()
    experiment_dir = Path(experiment_dir or Path(__file__).resolve().parent).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    plan_bytes = plan_path.read_bytes()
    plan_sha256 = hashlib.sha256(plan_bytes).hexdigest()
    plan = json.loads(plan_bytes)
    missing = sorted(set(plan["epochs"]) - set(sectors))
    if missing:
        raise ValueError(f"missing sector mapping for epochs: {missing}")
    acquisition_jobs = []
    for epoch_label, epoch in plan["epochs"].items():
        sector = sectors[epoch_label]
        for window in epoch["windows"]:
            acquisition_jobs.append((epoch_label, epoch, window, sector))
    availability = {}
    if precheck_coverage:
        availability = precheck_plan_window_coverage(plan, sectors, output_root)
    acquisitions = []
    scans = []
    with ThreadPoolExecutor(max_workers=int(acquire_workers)) as acquire_pool:
        acquisition_futures = {}
        for epoch_label, epoch, window, sector in acquisition_jobs:
            acquisition_args = (
                window, epoch_label, output_root, sector, epoch_cutout_shape(epoch),
            )
            if precheck_coverage:
                acquisition_args = acquisition_args + (availability.get(
                    (sector, round(float(window["center_ra_deg"]), 8), round(float(window["center_dec_deg"]), 8)),
                ),)
            acquisition_futures[acquire_pool.submit(acquire_window, *acquisition_args)] = (epoch_label, window)
        if scan_windows:
            with ThreadPoolExecutor(max_workers=int(scan_workers)) as scan_pool:
                scan_futures = {}
                for acquisition_future in as_completed(acquisition_futures):
                    acquisition = acquisition_future.result()
                    acquisitions.append(acquisition)
                    scan_futures[
                        scan_pool.submit(run_scan, experiment_dir, acquisition, output_root, python_executable, scan_args)
                    ] = acquisition
                for scan_future in as_completed(scan_futures):
                    scans.append(scan_future.result())
        else:
            for acquisition_future in as_completed(acquisition_futures):
                acquisitions.append(acquisition_future.result())
    acquisitions.sort(key=lambda row: (row["epoch_label"], row["window_index"]))
    scans.sort(key=lambda row: (row["epoch_label"], row["window_index"]))
    return write_execution_manifest(
        plan_sha256, output_root, acquisitions, scans, scan_args,
        Path(manifest_path) if manifest_path is not None else output_root / "moving-followup-execution-manifest.json",
    )


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", default=str(Path(__file__).with_name("moving-followup-plan-tno2-validation.json")))
    parser.add_argument("--output-root", default=str(Path(__file__).with_name("moving-followup-execution")))
    parser.add_argument("--sector", action="append", default=[], help="epoch=sector mapping; repeatable")
    parser.add_argument("--acquire-workers", type=int, default=2)
    parser.add_argument("--scan-workers", type=int, default=1)
    parser.add_argument("--epsf-solver", default="fast-normal-equations-v1")
    parser.add_argument("--strict-epsf", action="store_true")
    parser.add_argument("--time-controls", action="store_true")
    parser.add_argument("--experiment-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args(argv)
    sectors = parse_sectors(args.sector or ["s59=59", "s73=73"])
    scan_args = ["--epsf-solver", "rank-revealing-gelsy" if args.strict_epsf else args.epsf_solver]
    if not args.time_controls:
        scan_args.append("--no-time-controls")
    manifest = execute_plan(
        args.plan, args.output_root, sectors,
        acquire_workers=args.acquire_workers,
        scan_workers=args.scan_workers,
        scan_args=scan_args,
        experiment_dir=args.experiment_dir,
    )
    print(json.dumps({
        "windows": len(manifest["acquisitions"]),
        "scans": len(manifest["scans"]),
        "consistency_filtered_total": sum(row["consistency_filtered_count"] for row in manifest["scans"]),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
