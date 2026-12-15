"""Simple sequential scan loop for v3: scan any epoch whose fits exists and metrics don't."""
import json, subprocess, sys, time
from pathlib import Path

EXP = Path("/home/ubuntu/repos/astro-discovery/experiments/tess-tno2-sector19")
ROOT = EXP / "mining-runs/powered-pilot-v3"
PY = "/home/ubuntu/repos/astro-discovery/.venv/bin/python"
SCAN_ARGS = ["--velocity-step","0.04","--min-speed","1.0","--max-speed","6.0","--parallactic-cone-deg","30.0",
             "--epsf-solver","fast-normal-equations-v1","--max-flux-chi2-per-dof","4.0","--oriented-velocity-grid"]

def pending():
    out=[]
    for fits in sorted(ROOT.glob("fields/field-*/raw/*.fits")):
        field=fits.parent.parent.name; ep=fits.stem
        scan_dir=fits.parent.parent/"scans"/ep
        metrics=scan_dir/f"matched-filter-scan-metrics-{ep}.json"
        if not metrics.exists(): out.append((field,ep,fits,scan_dir,metrics))
    return out

def main():
    while True:
        todo=pending()
        if not todo:
            time.sleep(120); continue
        # scan every pending epoch once per cycle: a persistently failing epoch
        # must not block the queue behind it
        for field,ep,fits,scan_dir,metrics in todo:
            if metrics.exists():
                continue
            scan_dir.mkdir(parents=True,exist_ok=True)
            log=scan_dir/"scan.log"
            cmd=[PY,str(EXP/"matched_filter_scan.py"),str(fits),
                 "--gaia-cache",str(scan_dir/"gaia-dr3-cache.ecsv"),
                 "--residual-cache",str(scan_dir/"gaia-residual-cache.npz"),
                 "--ephemeris-cache",str(EXP/"tess-ephemeris-cache"),
                 "--out",str(scan_dir),"--metrics-name",metrics.name]+SCAN_ARGS
            t0=time.time()
            with open(log,"w") as lh:
                rc=subprocess.run(cmd,stdout=lh,stderr=subprocess.STDOUT,timeout=14400).returncode
            print(f"{field}/{ep}: rc={rc} {time.time()-t0:.0f}s",flush=True)
            if rc == 0 and not metrics.exists():
                print(f"{field}/{ep}: scan exited 0 without metrics, skipping",flush=True)

if __name__=="__main__":
    main()
