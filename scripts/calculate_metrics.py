#!/usr/bin/env python3
"""Recompute standard and local trajectory metrics for saved predictions."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from utils.metrics import local_trend_metrics, metric


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path, help="directory containing pred.npy and true.npy")
    parser.add_argument("--output", type=Path, default=None, help="defaults to <result_dir>/metrics.yaml")
    return parser.parse_args()


def main():
    args = parse_args()
    pred_path = args.result_dir / "pred.npy"
    true_path = args.result_dir / "true.npy"
    if not pred_path.is_file() or not true_path.is_file():
        raise FileNotFoundError(f"Expected {pred_path} and {true_path}")
    pred, true = np.load(pred_path), np.load(true_path)
    mae, mse, rmse, mape, mspe, mre = metric(pred, true)
    values = {
        "mae": float(mae), "mse": float(mse), "rmse": float(rmse),
        "mape": float(mape), "mspe": float(mspe), "mre": float(mre),
    }
    values.update(local_trend_metrics(pred, true))
    output = args.output or args.result_dir / "metrics.yaml"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as handle:
        yaml.safe_dump(values, handle, default_flow_style=False, sort_keys=False)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
