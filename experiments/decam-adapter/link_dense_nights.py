"""Link tracklets across the dense r-band nights (2012-11-02/03/05/09).

Reads each night's triage-results.json, converts hits to tracklets with the
night's median epoch, runs the linear linker, and cross-checks linked chains
against SkyBoT: chains matching known objects are positive controls; chains
matching nothing are discovery leads.
"""
import json
import sys
from pathlib import Path

import numpy as np
from astropy.time import Time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from link_nights import fit_linear_track, link_tracklets
from check_skybot import skybot_cone


def load_tracklets(series_dirs):
    tracklets = []
    for series in series_dirs:
        series = Path(series)
        tri = series / "triage-results.json"
        if not tri.exists():
            print(f"skip {series.name}: no triage results")
            continue
        rows = json.loads(tri.read_text())
        idxp = series / "series-index.json"
        if idxp.exists():
            metas = json.loads(idxp.read_text())
        else:
            metas = [json.loads(p.read_text()) for p in sorted(series.glob("cutout-*.json"))]
        if not metas:
            continue
        jds = [Time(m["date_obs"].replace(" ", "T")[:19], format="isot").jd for m in metas]
        epoch = float(np.median(jds))
        night = series.name
        for r in rows:
            # Static-vetoed hits are subtraction artifacts, not anchors:
            # linking them across nights manufactures false leads.
            if r.get("verdict") == "STATIC_ARTIFACT":
                continue
            # A hit in one night is a tracklet anchor: scan hits give position
            # at the reference epoch of that night's cube.
            tracklets.append({
                "epoch_jd": epoch,
                "ra": r["ra"], "dec": r["dec"],
                "night": night, "snr": r["snr"], "vx": r["vx"], "vy": r["vy"],
                "verdict": r["verdict"],
                "known_names": [m["name"] for m in r.get("skybot_matches", [])],
            })
    return tracklets


def main(dirs, out_path):
    tracklets = load_tracklets(dirs)
    print(f"{len(tracklets)} tracklets from {len(dirs)} nights")
    chains = link_tracklets(tracklets, max_chi2=1e-4)
    print(f"{len(chains)} linked chains")
    out = []
    for c in chains:
        # verify against skybot at the chain's mean epoch
        fit = c["fit"]
        tmid = float(np.mean([t["epoch_jd"] for t in c["tracklets"]]))
        data = skybot_cone(fit["ra_mid"], fit["dec_mid"], tmid, 90)
        if isinstance(data, dict):
            for key in ("data", "objects", "results", "list"):
                if isinstance(data.get(key), list):
                    data = data[key]
                    break
            else:
                data = []
        names = []
        if isinstance(data, list):
            names = [m["Name"] for m in data if isinstance(m, dict) and "Name" in m]
        # Velocity self-consistency veto (lesson 30): a real mover shows the same
        # speed within a night (scan vx,vy) as across nights (chain fit). Edge
        # artifacts at repeated sky positions link into chains whose cross-night
        # speed contradicts the member tracklets' own scan speeds. Magnitudes are
        # rotation-invariant so no CD-matrix bookkeeping is needed.
        PX2DEG = 0.2623 / 3600.0
        import math as _math
        cosdec = _math.cos(_math.radians(fit["dec_mid"]))
        chain_speed = float(((fit["vra"] * cosdec)**2 + fit["vdec"]**2) ** 0.5)
        consistent_speed = True
        for t in c["tracklets"]:
            member_px_speed = float((t.get("vx", 0)**2 + t.get("vy", 0)**2) ** 0.5)
            member_speed = member_px_speed * PX2DEG
            if member_px_speed < 30.0 or chain_speed <= 0:
                # Slow within-night tracklets are too coarsely measured on the
                # scan grid for a meaningful ratio (a 20 px/day TNO is one grid
                # cell); the veto would kill real slow leads. Skip them.
                continue
            ratio = chain_speed / member_speed
            if ratio < 1/1.5 or ratio > 1.5:
                consistent_speed = False
                break
        if not consistent_speed:
            continue
        known_in_tracklets = sorted({n for t in c["tracklets"] for n in t["known_names"]})
        # A chain is KNOWN only when one single object identity explains the
        # matches: the midpoint cone match and all member matches must agree.
        # Mixed or member-only partial matches do not clear the chain.
        consistent = bool(names) and (not known_in_tracklets or set(known_in_tracklets) == set(names) or len(set(known_in_tracklets)) == 1 and set(known_in_tracklets) <= set(names))
        if consistent:
            verdict = "KNOWN"
        elif c["n_nights"] <= 2:
            # Two-point chains fit a line exactly by construction: chi2 carries
            # no discrimination, so they can never be discovery leads.
            verdict = "TENTATIVE"
        else:
            verdict = "LEAD"
        out.append({
            "n_nights": c["n_nights"], "verdict": verdict,
            "ra": fit["ra_mid"], "dec": fit["dec_mid"],
            "vra_deg_day": fit["vra"], "vdec_deg_day": fit["vdec"],
            "chi2": fit["chi2_per_dof"], "resid_mas": fit["resid_mas"],
            "skybot_at_link": names, "known_in_tracklets": known_in_tracklets,
            "members": [{"night": t["night"], "snr": t["snr"], "ra": t["ra"], "dec": t["dec"]} for t in c["tracklets"]],
        })
        print(f"{verdict} chain {c['n_nights']}n ra {fit['ra_mid']:.4f} dec {fit['dec_mid']:.4f} "
              f"v({fit['vra']*3600:.2f},{fit['vdec']*3600:.2f})as/h chi2 {fit['chi2_per_dof']:.1e} {names or known_in_tracklets}")
    Path(out_path).write_text(json.dumps(out, indent=1))
    print(f"written {out_path}")
    leads = [c for c in out if c["verdict"] == "LEAD"]
    print(f"=== {len(leads)} LEADS, {len(out) - len(leads)} KNOWN chains ===")


if __name__ == "__main__":
    dirs = [Path.home() / f"dense-2012-11-0{d}-r" for d in (2, 3, 5, 9)]
    main(dirs, Path.home() / "dense-link-results.json")
