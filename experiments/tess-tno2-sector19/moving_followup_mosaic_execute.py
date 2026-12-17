"""Assemble per-epoch TESScut mosaics and execute production scans on them."""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from moving_followup_execute import restore_compressed_cutout, scan_code_fingerprint, write_scan_sidecar  # noqa: E402
from moving_followup_link import sha256_file  # noqa: E402
from moving_followup_mosaic import assemble_binned_mosaic, compact_write  # noqa: E402


class MosaicGpuMemoryExceeded(RuntimeError):
    """Mosaic scan exceeds GPU memory deterministically; retrying cannot help."""


def load_json(path):
    return json.loads(Path(path).read_text())


def group_acquisitions(manifest):
    groups = {}
    for row in manifest["acquisitions"]:
        groups.setdefault(row["epoch_label"], []).append(row)
    return {
        label: sorted(rows, key=lambda row: int(row["window_index"]))
        for label, rows in groups.items()
    }


def mosaic_epoch_dirname(epoch_label, bin_hours):
    bin_text = f"{float(bin_hours):g}".replace("-", "m").replace(".", "p")
    if bin_text == "3":
        return f"{epoch_label}-mosaic"
    return f"{epoch_label}-mosaic-bin{bin_text}h"


def mosaic_manifest_filename(bin_hours):
    bin_text = f"{float(bin_hours):g}".replace("-", "m").replace(".", "p")
    if bin_text == "3":
        return "moving-followup-mosaic-execution-manifest.json"
    return f"moving-followup-mosaic-execution-bin{bin_text}h-manifest.json"


def mosaic_sidecar_matches(sidecar_path, acquisitions, mosaic_fits_path, bin_hours):
    if not Path(sidecar_path).exists() or not Path(mosaic_fits_path).exists():
        return False
    try:
        sidecar = load_json(sidecar_path)
    except json.JSONDecodeError:
        return False
    expected_hashes = [row["fits_sha256"] for row in acquisitions]
    actual_hashes = [row["sha256"] for row in sidecar.get("tiles", [])]
    return (
        actual_hashes == expected_hashes
        and float(sidecar.get("bin_hours", -1.0)) == float(bin_hours)
        and sidecar.get("mosaic_fits_sha256") == sha256_file(mosaic_fits_path)
    )


def assemble_epoch_mosaic(epoch_label, acquisitions, output_root, bin_hours=3.0):
    workdir = Path(output_root) / mosaic_epoch_dirname(epoch_label, bin_hours)
    mosaic_fits = workdir / "mosaic-binned.fits"
    sidecar_path = workdir / "mosaic-sidecar.json"
    if mosaic_sidecar_matches(sidecar_path, acquisitions, mosaic_fits, bin_hours):
        return load_json(sidecar_path)
    paths = [row["fits_path"] for row in acquisitions]
    for path in paths:
        restore_compressed_cutout(path)
    return assemble_binned_mosaic(paths, mosaic_fits, sidecar_path, bin_hours=bin_hours)


def run_mosaic_scan(experiment_dir, epoch_label, mosaic_sidecar, output_root, python_executable=None, scan_args=None):
    experiment_dir = Path(experiment_dir).resolve()
    output_root = Path(output_root).resolve()
    python_executable = python_executable or sys.executable
    workdir = output_root / mosaic_epoch_dirname(epoch_label, mosaic_sidecar.get("bin_hours", 3.0))
    fits_path = Path(mosaic_sidecar["mosaic_fits_path"]).resolve()
    fits_sha256 = mosaic_sidecar["mosaic_fits_sha256"]
    output_dir = workdir / "scan"
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "matched-filter-scan-metrics.json"
    script_path = experiment_dir / "matched_filter_scan.py"
    scan_sidecar_path = output_dir / "scan-execution.json"
    scan_args = list(scan_args or [])
    if metrics_path.exists():
        from moving_followup_execute import scan_execution_matches  # noqa: PLC0415

        if not scan_execution_matches(scan_sidecar_path, script_path, fits_sha256, scan_args, metrics_path):
            raise RuntimeError(f"existing mosaic scan does not match current scan inputs/settings: {metrics_path}")
    if not metrics_path.exists():
        code_fingerprint_before = scan_code_fingerprint(script_path)
        command = [
            str(python_executable), str(script_path), str(fits_path),
            "--gaia-cache", str(workdir / "gaia-cache.ecsv"),
            "--residual-cache", str(workdir / "gaia-residual-cache.npz"),
            "--ephemeris-cache", str(workdir / "tess-ephemeris-cache"),
            "--out", str(output_dir),
            "--metrics-name", "matched-filter-scan-metrics.json",
            *scan_args,
        ]
        environment = dict(os.environ)
        environment.setdefault("OPENBLAS_NUM_THREADS", "1")
        environment.setdefault("OMP_NUM_THREADS", "1")
        environment.setdefault("MKL_NUM_THREADS", "1")
        completed = subprocess.run(
            command, cwd=experiment_dir, env=environment,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False,
        )
        (workdir / "scan.stdout.log").write_text(completed.stdout)
        (workdir / "scan.stderr.log").write_text(completed.stderr)
        if completed.returncode != 0:
            if "OutOfMemoryError" in completed.stderr:
                raise MosaicGpuMemoryExceeded(
                    f"mosaic scan exceeds GPU memory for {workdir}; see scan.stderr.log"
                )
            raise RuntimeError(f"mosaic scan failed for {workdir}; see scan.stderr.log")
        if scan_code_fingerprint(script_path) != code_fingerprint_before:
            raise RuntimeError(f"scan code changed while scanning {workdir}; not recording provenance")
        write_scan_sidecar(
            script_path, fits_sha256, scan_args, metrics_path, scan_sidecar_path,
            code_fingerprint=code_fingerprint_before,
        )
    metrics = load_json(metrics_path)
    if metrics.get("fits_sha256") != fits_sha256:
        raise RuntimeError(f"mosaic scan metrics do not match mosaic FITS bytes: {metrics_path}")
    return {
        "epoch_label": epoch_label,
        "scan_metrics_path": str(metrics_path),
        "scan_metrics_sha256": sha256_file(metrics_path),
        "fits_sha256": fits_sha256,
        "epsf_solver": metrics.get("epsf_solver"),
        "consistency_filtered_count": int(metrics.get("post_selection_consistency_filtered_count", 0)),
    }


def write_stable_manifest(payload, path, volatile_keys=("runtime_seconds",)):
    """Write a manifest only when semantic content changes.

    Runtime bookkeeping must not alter immutable artifact identity: otherwise a
    cache-only rerun would invalidate downstream artifacts that hash the
    manifest even though every input and scan output is unchanged.
    """
    path = Path(path)
    if path.exists():
        try:
            existing = load_json(path)
        except json.JSONDecodeError:
            existing = None
        if existing is not None:
            existing_semantic = {key: value for key, value in existing.items() if key not in volatile_keys}
            payload_semantic = {key: value for key, value in payload.items() if key not in volatile_keys}
            if existing_semantic == payload_semantic:
                return existing
    compact_write(payload, path)
    return payload


def execute_mosaic_scans(execution_manifest_path, output_root, experiment_dir=None, bin_hours=3.0,
                         scan_workers=1, scan_args=None):
    started = time.time()
    execution_manifest_path = Path(execution_manifest_path).resolve()
    output_root = Path(output_root).resolve()
    experiment_dir = Path(experiment_dir or Path(__file__).resolve().parent).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    manifest = load_json(execution_manifest_path)
    groups = group_acquisitions(manifest)
    mosaic_sidecars = {}
    for label, acquisitions in groups.items():
        mosaic_sidecars[label] = assemble_epoch_mosaic(label, acquisitions, output_root, bin_hours=bin_hours)
    scans = []
    with ThreadPoolExecutor(max_workers=int(scan_workers)) as pool:
        futures = {
            pool.submit(
                run_mosaic_scan, experiment_dir, label, mosaic_sidecars[label], output_root,
                None, scan_args,
            ): label
            for label in groups
        }
        for future in as_completed(futures):
            scans.append(future.result())
    scans.sort(key=lambda row: row["epoch_label"])
    payload = {
        "artifact_type": "moving-followup-mosaic-execution",
        "artifact_version": 1,
        "source_execution_manifest_sha256": sha256_file(execution_manifest_path),
        "scan_args": list(scan_args or []),
        "bin_hours": float(bin_hours),
        "epochs": {
            label: {
                "mosaic_sidecar_path": str(output_root / mosaic_epoch_dirname(label, mosaic_sidecars[label]["bin_hours"]) / "mosaic-sidecar.json"),
                "mosaic_fits_sha256": mosaic_sidecars[label]["mosaic_fits_sha256"],
                "shape": mosaic_sidecars[label]["shape"],
                "tile_count": len(mosaic_sidecars[label]["tiles"]),
                "wcs_consistency": mosaic_sidecars[label]["wcs_consistency"],
            }
            for label in groups
        },
        "scans": scans,
        "runtime_seconds": time.time() - started,
    }
    manifest_path = output_root / mosaic_manifest_filename(bin_hours)
    return write_stable_manifest(payload, manifest_path)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--execution-manifest", type=Path, default=Path(__file__).with_name("moving-followup-execution") / "moving-followup-execution-manifest.json")
    parser.add_argument("--output-root", type=Path, default=Path(__file__).with_name("moving-followup-mosaic-execution"))
    parser.add_argument("--experiment-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--bin-hours", type=float, default=3.0)
    parser.add_argument("--scan-workers", type=int, default=1)
    parser.add_argument("--epsf-solver", default="fast-normal-equations-v1")
    parser.add_argument("--strict-epsf", action="store_true")
    parser.add_argument("--time-controls", action="store_true")
    args = parser.parse_args(argv)
    scan_args = ["--epsf-solver", "rank-revealing-gelsy" if args.strict_epsf else args.epsf_solver]
    if not args.time_controls:
        scan_args.append("--no-time-controls")
    manifest = execute_mosaic_scans(
        args.execution_manifest, args.output_root, experiment_dir=args.experiment_dir,
        bin_hours=args.bin_hours, scan_workers=args.scan_workers, scan_args=scan_args,
    )
    print(json.dumps({
        "epochs": sorted(manifest["epochs"]),
        "scans": len(manifest["scans"]),
        "shapes": {label: row["shape"] for label, row in manifest["epochs"].items()},
        "consistency_filtered_total": sum(row["consistency_filtered_count"] for row in manifest["scans"]),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
