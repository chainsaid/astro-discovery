"""Fit the Lambert/two-body chain to quadratic-refined TESS candidate measurements."""
import argparse
import json
from pathlib import Path

from orbit_fit import json_ready, scan_lambert_chain


def load_refined_observation(label, blind_metrics_path, refined_path):
    from orbit_fit import SkyObservation

    blind = json.loads(Path(blind_metrics_path).read_text(encoding="utf-8"))
    refined_data = json.loads(Path(refined_path).read_text(encoding="utf-8"))
    sky = refined_data["sky"]
    return SkyObservation(
        label=label,
        jd=float(blind["reference_epoch_btjd"]) + 2457000.0,
        ra_deg=sky["ra_deg"],
        dec_deg=sky["dec_deg"],
        dra_deg_day=sky["dra_deg_day"],
        ddec_deg_day=sky["ddec_deg_day"],
    )


def load_refined_observations(epoch_args):
    return [
        load_refined_observation(label, blind_metrics, refined)
        for label, blind_metrics, refined in epoch_args
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epoch", nargs=3, action="append", required=True,
                        metavar=("LABEL", "BLIND_METRICS", "CURVE_REFINED_JSON"))
    parser.add_argument("--out", type=Path, default=Path("orbit-refined-metrics.json"))
    parser.add_argument("--distance-min", type=float, default=25.0)
    parser.add_argument("--distance-max", type=float, default=100.0)
    parser.add_argument("--distance-step", type=float, default=5.0)
    parser.add_argument("--position-sigma-arcsec", type=float, default=8.0)
    parser.add_argument("--rate-sigma-deg-day", type=float, default=5e-4)
    parser.add_argument("--no-light-time", action="store_true")
    args = parser.parse_args()

    observations = load_refined_observations(args.epoch)
    result = scan_lambert_chain(
        observations,
        distance_min=args.distance_min,
        distance_max=args.distance_max,
        distance_step=args.distance_step,
        position_sigma_arcsec=args.position_sigma_arcsec,
        rate_sigma_deg_day=args.rate_sigma_deg_day,
        light_time=not args.no_light_time,
    )
    result["input_observations"] = [observation.__dict__ for observation in observations]
    args.out.write_text(json.dumps(json_ready(result), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    best = result["best"]
    print(json.dumps(json_ready({
        "rho1": best["rho1_au"],
        "rho2": best["rho2_au"],
        "chi2": best["chi2"],
        "physical": best["physical"],
        "elements": best["elements"],
    }), indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
