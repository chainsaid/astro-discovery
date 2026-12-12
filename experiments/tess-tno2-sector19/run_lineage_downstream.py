"""Run the posterior-dependent downstream validation cascade in dependency order."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from artifact_manifest import write_manifest

ROOT = Path(__file__).resolve().parent
POSTERIOR = "orbit-state-posterior-joint-extendedps1-imagelevel.json"
PY = sys.executable


def experiment_path(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def experiment_relative_path(path):
    path = Path(path)
    try:
        return path.relative_to(ROOT)
    except ValueError:
        return path


def archive_cmd(seasons, out, cache, metadata_cache, filtercode="zr", tap=False, jd_range=None, one_per_night=False, min_maglimit=20.0):
    cmd = [
        PY, "ztf_extended_archive.py",
        "--posterior", POSTERIOR,
        "--seasons", *[str(x) for x in seasons],
        "--out", out,
        "--cache", cache,
        "--metadata-cache", metadata_cache,
        "--filtercode", filtercode,
        "--metadata-size-deg", "1.5",
        "--min-maglimit", str(min_maglimit),
        "--download-workers", "2",
    ]
    if tap:
        cmd.extend(["--metadata-service", "tap"])
    if jd_range is not None:
        cmd.extend(["--jd-range", *[str(x) for x in jd_range]])
    if one_per_night:
        cmd.append("--one-per-night")
    return cmd


def scan_cmd(stacks, validation, groups, samples, out, extra=(), local_inverse=True):
    weight = ["--local-inverse-variance"] if local_inverse else []
    return [
        PY, "ztf_posterior_scan.py",
        "--stacks", stacks,
        "--validation-metrics", validation,
        "--posterior", POSTERIOR,
        "--groups", *groups,
        "--samples", str(samples),
        "--workers", "8",
        *weight,
        *extra,
        "--out", out,
    ]


def subset_cmd(stacks, validation, groups, out, leave_one=False):
    cmd = [
        PY, "ztf_subset_validation.py",
        "--stacks", stacks,
        "--validation-metrics", validation,
        "--posterior", POSTERIOR,
        "--groups", *groups,
        "--samples", "40",
        "--workers", "8",
        "--local-inverse-variance",
    ]
    if leave_one:
        cmd.append("--leave-one-night-out")
    return [*cmd, "--out", out]


def injection_cmd(stacks, validation, groups, flux_scales, offset, out):
    return [
        PY, "ztf_injection_recovery.py",
        "--stacks", stacks,
        "--validation-metrics", validation,
        "--posterior", POSTERIOR,
        "--groups", *groups,
        "--workers", "8",
        "--local-noise-size", "11",
        "--local-inverse-variance",
        "--flux-scales", *[str(x) for x in flux_scales],
        "--injection-offset-pixels", *[str(x) for x in offset],
        "--out", out,
    ]


def coverage_cmd(stacks, validation, group, out):
    return [
        PY, "ztf_posterior_track_coverage.py",
        "--stacks", stacks,
        "--validation-metrics", validation,
        "--posterior", POSTERIOR,
        "--group", group,
        "--samples", "160",
        "--out", out,
    ]


def crossfilter_cmd(reference_scan, reference_dir, comparison_dir, group, out):
    return [
        PY, "ztf_cross_filter_check.py",
        "--reference-scan", reference_scan,
        "--reference-stacks", f"{reference_dir}/ztf-extended-stacks.npz",
        "--reference-validation-metrics", f"{reference_dir}/ztf-extended-validation-metrics.json",
        "--comparison-stacks", f"{comparison_dir}/ztf-extended-stacks.npz",
        "--comparison-validation-metrics", f"{comparison_dir}/ztf-extended-validation-metrics.json",
        "--group", group,
        "--posterior", POSTERIOR,
        "--out", out,
    ]


def stages():
    ext = "ztf-extended-validation"
    zg23 = "ztf-2023g-validation"
    zr25 = "ztf-2025-validation"
    zg25 = "ztf-2025g-validation"
    zr26 = "ztf-2026pre-validation"
    night26 = "ztf-2026pre-nightly-validation"
    return [
        ("archive-2020-2024-zr", archive_cmd([2020, 2021, 2022, 2023, 2024], ext, "ztf-ext-cache", "ztf-ext-cache/metadata")),
        ("archive-2023-zg", archive_cmd([2023], zg23, "ztf-2023g-cache", "ztf-2023g-cache/metadata", filtercode="zg", tap=True)),
        ("archive-2025-zr", archive_cmd([2025], zr25, "ztf-2025-cache", "ztf-2025-cache/metadata", tap=True)),
        ("archive-2025-zg", archive_cmd([2025], zg25, "ztf-2025g-cache", "ztf-2025g-cache/metadata", filtercode="zg", tap=True)),
        ("archive-2026-primary", archive_cmd([2026], zr26, "ztf-2026pre-cache", "ztf-2026pre-cache/metadata", tap=True, jd_range=[2461200.0, 2461279.0])),
        ("archive-2026-nightly", archive_cmd([2026], night26, "ztf-2026pre-nightly-cache", "ztf-2026pre-nightly-cache/metadata", tap=True, jd_range=[2461200.0, 2461279.0], one_per_night=True, min_maglimit=0.0)),
        ("scan-2023-zr", scan_cmd(f"{ext}/ztf-extended-stacks.npz", f"{ext}/ztf-extended-validation-metrics.json", ["2023"], 160, "ztf-extendedps1-scan-2023-s160-metrics.json")),
        ("scan-2023-zg", scan_cmd(f"{zg23}/ztf-extended-stacks.npz", f"{zg23}/ztf-extended-validation-metrics.json", ["2023"], 160, "ztf-extendedps1-2023g-scan-s160-metrics.json")),
        ("scan-2020-2024", scan_cmd(f"{ext}/ztf-extended-stacks.npz", f"{ext}/ztf-extended-validation-metrics.json", ["2020", "2021", "2022", "2023", "2024"], 40, "ztf-extendedps1-scan-2020-2024-metrics.json")),
        ("scan-2025-zr", scan_cmd(f"{zr25}/ztf-extended-stacks.npz", f"{zr25}/ztf-extended-validation-metrics.json", ["2025"], 40, "ztf-extendedps1-2025-scan-metrics.json")),
        ("scan-2025-zg", scan_cmd(f"{zg25}/ztf-extended-stacks.npz", f"{zg25}/ztf-extended-validation-metrics.json", ["2025"], 40, "ztf-extendedps1-2025g-scan-metrics.json")),
        ("scan-2026-primary", scan_cmd(f"{zr26}/ztf-extended-stacks.npz", f"{zr26}/ztf-extended-validation-metrics.json", ["2026"], 160, "ztf-extendedps1-scan-2026pre-s160-metrics.json")),
        ("scan-2026-nightly", scan_cmd(f"{night26}/ztf-extended-stacks.npz", f"{night26}/ztf-extended-validation-metrics.json", ["2026"], 160, "ztf-extendedps1-scan-2026pre-nightly-s160-metrics.json")),
        ("scan-2026-scalar", scan_cmd(f"{zr26}/ztf-extended-stacks.npz", f"{zr26}/ztf-extended-validation-metrics.json", ["2026"], 160, "ztf-extendedps1-scan-2026pre-scalar-metrics.json", local_inverse=False)),
        ("scan-2026-nomask", scan_cmd(f"{zr26}/ztf-extended-stacks.npz", f"{zr26}/ztf-extended-validation-metrics.json", ["2026"], 160, "ztf-extendedps1-scan-2026pre-nomask-metrics.json", extra=("--no-artifact-mask",))),
        ("subsets-2023", subset_cmd(f"{ext}/ztf-extended-stacks.npz", f"{ext}/ztf-extended-validation-metrics.json", ["2023"], "ztf-extendedps1-2023-subsets-metrics.json")),
        ("loo-2023", subset_cmd(f"{ext}/ztf-extended-stacks.npz", f"{ext}/ztf-extended-validation-metrics.json", ["2023"], "ztf-extendedps1-2023-leave-one-night-out-metrics.json", leave_one=True)),
        ("subsets-2025-zr", subset_cmd(f"{zr25}/ztf-extended-stacks.npz", f"{zr25}/ztf-extended-validation-metrics.json", ["2025"], "ztf-extendedps1-2025-subsets-metrics.json")),
        ("loo-2025-zr", subset_cmd(f"{zr25}/ztf-extended-stacks.npz", f"{zr25}/ztf-extended-validation-metrics.json", ["2025"], "ztf-extendedps1-2025-leave-one-night-out-metrics.json", leave_one=True)),
        ("subsets-2025-zg", subset_cmd(f"{zg25}/ztf-extended-stacks.npz", f"{zg25}/ztf-extended-validation-metrics.json", ["2025"], "ztf-extendedps1-2025g-subsets-metrics.json")),
        ("loo-2025-zg", subset_cmd(f"{zg25}/ztf-extended-stacks.npz", f"{zg25}/ztf-extended-validation-metrics.json", ["2025"], "ztf-extendedps1-2025g-leave-one-night-out-metrics.json", leave_one=True)),
        ("subsets-2026", subset_cmd(f"{zr26}/ztf-extended-stacks.npz", f"{zr26}/ztf-extended-validation-metrics.json", ["2026"], "ztf-extendedps1-2026pre-subsets-metrics.json")),
        ("loo-2026", subset_cmd(f"{zr26}/ztf-extended-stacks.npz", f"{zr26}/ztf-extended-validation-metrics.json", ["2026"], "ztf-extendedps1-2026pre-leave-one-night-out-metrics.json", leave_one=True)),
        ("loo-2026-nightly", subset_cmd(f"{night26}/ztf-extended-stacks.npz", f"{night26}/ztf-extended-validation-metrics.json", ["2026"], "ztf-extendedps1-2026pre-nightly-leave-one-night-out-metrics.json", leave_one=True)),
        ("injection-2023-zr", injection_cmd(f"{ext}/ztf-extended-stacks.npz", f"{ext}/ztf-extended-validation-metrics.json", ["2023"], [0.05, 0.1, 0.25], [4.5, 20.5], "ztf-extendedps1-2023r-local-injection-faint-metrics.json")),
        ("injection-2023-zg", injection_cmd(f"{zg23}/ztf-extended-stacks.npz", f"{zg23}/ztf-extended-validation-metrics.json", ["2023"], [0.05, 0.1, 0.25], [4.5, 20.5], "ztf-extendedps1-2023g-local-injection-faint-metrics.json")),
        ("injection-2025-zr", injection_cmd(f"{zr25}/ztf-extended-stacks.npz", f"{zr25}/ztf-extended-validation-metrics.json", ["2025"], [0.25, 0.5, 1.0], [35.0, -25.0], "ztf-extendedps1-2025-injection-metrics.json")),
        ("injection-2025-zg", injection_cmd(f"{zg25}/ztf-extended-stacks.npz", f"{zg25}/ztf-extended-validation-metrics.json", ["2025"], [0.25, 0.5, 1.0], [35.0, -25.0], "ztf-extendedps1-2025g-injection-metrics.json")),
        ("injection-2026", injection_cmd(f"{zr26}/ztf-extended-stacks.npz", f"{zr26}/ztf-extended-validation-metrics.json", ["2026"], [0.25, 0.5, 1.0], [35.0, -25.0], "ztf-extendedps1-2026pre-injection-metrics.json")),
        ("injection-2026-nightly", injection_cmd(f"{night26}/ztf-extended-stacks.npz", f"{night26}/ztf-extended-validation-metrics.json", ["2026"], [0.25, 0.5, 1.0], [35.0, -25.0], "ztf-extendedps1-2026pre-nightly-injection-metrics.json")),
        ("crossfilter-2023", crossfilter_cmd("ztf-extendedps1-scan-2023-s160-metrics.json", ext, zg23, "2023", "ztf-extendedps1-2023-cross-filter-metrics.json")),
        ("crossfilter-2025", crossfilter_cmd("ztf-extendedps1-2025-scan-metrics.json", zr25, zg25, "2025", "ztf-extendedps1-2025-cross-filter-metrics.json")),
        ("coverage-2023", coverage_cmd(f"{ext}/ztf-extended-stacks.npz", f"{ext}/ztf-extended-validation-metrics.json", "2023", "ztf-extendedps1-posterior-track-coverage-2023-metrics.json")),
        ("coverage-2026", coverage_cmd(f"{zr26}/ztf-extended-stacks.npz", f"{zr26}/ztf-extended-validation-metrics.json", "2026", "ztf-extendedps1-posterior-track-coverage-2026pre-metrics.json")),
        ("scan-strong-2023", [
            PY, "ztf_posterior_scan.py",
            "--stacks", f"{ext}/ztf-extended-stacks.npz",
            "--validation-metrics", f"{ext}/ztf-extended-validation-metrics.json",
            "--posterior", "orbit-state-strongps1-least-squares-scan-input.json",
            "--groups", "2023",
            "--samples", "1",
            "--workers", "8",
            "--local-inverse-variance",
            "--out", "ztf-strongps1-scan-2023-metrics.json",
        ]),
        ("igaps-catalog-validation", [
            PY, "igaps_catalog_validation.py",
            "--posterior", POSTERIOR,
            "--out", "igaps-extendedps1-catalog-validation-metrics.json",
            "--posterior-samples", "160",
        ]),
        ("igaps-orbit-consistency", [
            PY, "igaps_orbit_consistency.py",
            "--posterior", POSTERIOR,
            "--catalog-metrics", "igaps-extendedps1-catalog-validation-metrics.json",
            "--strong-sensitivity-orbit", "orbit-state-strongps1-least-squares-scan-input.json",
            "--out", "igaps-extendedps1-orbit-consistency-metrics.json",
            "--workers", "8",
        ]),
        ("igaps-population-control", [
            PY, "igaps_population_control.py",
            "--center-from-catalog-metrics", "igaps-extendedps1-catalog-validation-metrics.json",
            "--out", "igaps-population-control-metrics.json",
        ]),
        ("ps1-detection-orbit-crosscheck", [
            PY, "ps1_detection_orbit_crosscheck.py",
            "--posterior", POSTERIOR,
            "--out", "ps1-detection-orbit-crosscheck-metrics.json",
            "--workers", "8",
        ]),
        ("ps1-orbit-sensitivity", [
            PY, "ps1_orbit_sensitivity.py",
            "--out", "ps1-orbit-sensitivity-metrics.json",
        ]),
        ("mpec-orbit-diagnostic", [
            PY, "mpec_orbit_diagnostic.py",
            "--out", "mpec-orbit-diagnostic-metrics.json",
        ]),
        ("independent-posterior-convergence", [
            PY, "independent_posterior_convergence.py",
            "--chains", "8",
            "--steps", "2000",
            "--burn", "500",
            "--workers", "8",
            "--seed", "20261212",
            "--kernel", "independence",
            "--proposal-covariance-scale", "1.0",
            "--initial-covariance-scale", "9.0",
            "--out", "independent-posterior-convergence-metrics.json",
            "--chain-checkpoint", "independent-posterior-convergence-lineage-chain.npz",
        ]),
        ("lineage-audit", [
            PY, "lineage_audit.py",
            "--root", ".",
            "--out", "lineage-audit-metrics.json",
        ]),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-at", default=None)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--manifest-out", type=Path, default=Path("lineage-downstream-run-manifest.json"))
    args = parser.parse_args()
    selected = stages()
    if args.only:
        wanted = set(args.only)
        selected = [row for row in selected if row[0] in wanted]
    elif args.start_at:
        names = [row[0] for row in selected]
        selected = selected[names.index(args.start_at):]
    results = []
    artifacts = []
    for name, cmd in selected:
        started = time.time()
        print(json.dumps({"stage": name, "status": "started"}), flush=True)
        completed = subprocess.run(cmd, cwd=ROOT)
        elapsed = time.time() - started
        if completed.returncode != 0:
            raise SystemExit(f"stage {name} failed with exit code {completed.returncode}")
        raw_out = Path(cmd[cmd.index("--out") + 1])
        out = experiment_path(raw_out)
        artifact = out / "ztf-extended-validation-metrics.json" if out.is_dir() else out
        artifact = experiment_relative_path(artifact)
        artifacts.append(artifact)
        results.append({"name": name, "command": cmd, "elapsed_seconds": elapsed, "output": str(raw_out), "manifest_artifact": str(artifact)})
        print(json.dumps({"stage": name, "status": "finished", "elapsed_seconds": elapsed}), flush=True)
    manifest_out = experiment_path(args.manifest_out)
    write_manifest(
        manifest_out,
        results,
        artifacts,
        root=ROOT,
        notes=["posterior-dependent downstream validation cascade after blind-chain lineage repair"],
    )
    print(json.dumps({"stages": len(results), "manifest": str(manifest_out)}), flush=True)


if __name__ == "__main__":
    main()
