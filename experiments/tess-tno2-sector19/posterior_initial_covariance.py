"""Write a covariance matrix for covariance-initialized Cartesian posterior reruns."""
import argparse
import json
from pathlib import Path

import numpy as np

from orbit_fit import json_ready


def covariance_from_posterior(path, scale=1.0):
    if float(scale) <= 0.0:
        raise ValueError("covariance scale must be positive")
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = np.asarray(data["planetary_state_posterior"]["thinned_state_samples"], dtype=float)
    if rows.ndim != 2 or rows.shape[0] < 2 or rows.shape[1] != 6:
        raise ValueError("posterior thinned_state_samples must be a two-dimensional array of six-dimensional states")
    covariance = np.cov(rows, rowvar=False) * float(scale)
    if not np.all(np.isfinite(covariance)) or np.any(np.diag(covariance) <= 0.0):
        raise ValueError("posterior covariance is not finite positive-diagonal")
    return covariance


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--posterior", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scale", type=float, default=1.0)
    args = parser.parse_args()
    covariance = covariance_from_posterior(args.posterior, scale=args.scale)
    payload = {
        "mode": "covariance of thinned Cartesian posterior samples; used only to initialize a longer independent chain",
        "source_posterior": str(args.posterior),
        "covariance_scale": float(args.scale),
        "covariance": covariance.tolist(),
    }
    args.out.write_text(json.dumps(json_ready(payload), separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(json_ready({"out": str(args.out), "diagonal": np.diag(covariance).tolist()}), separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
