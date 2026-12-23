import json
import os

import numpy as np
import torch

try:
    from joblib import Parallel, delayed
except ImportError:
    Parallel = None
    delayed = None

try:
    from statsmodels.stats.diagnostic import acorr_ljungbox
except ImportError:
    acorr_ljungbox = None



def _train_matrix_from_dataset(train_data):
    if train_data is None:
        return None, None

    if hasattr(train_data, "data_y"):
        matrix = train_data.data_y
    elif hasattr(train_data, "data_x"):
        matrix = train_data.data_x
    else:
        raise ValueError("train_data must expose data_y or data_x")

    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError(f"Expected 2D train matrix, got shape {matrix.shape}")

    channel_names = [f"channel_{idx}" for idx in range(matrix.shape[1])]
    return matrix, channel_names


def _gaussian_residuals(windows, h, dist2):
    with torch.no_grad():
        x = torch.tensor(windows, dtype=torch.float32)
        kernel = torch.exp(-0.5 * dist2 / (h**2))
        weights = kernel / kernel.sum(dim=1, keepdim=True)
        trend = x @ weights.T
        return (x - trend).numpy()


def _ljung_box_score(series, max_lag):
    series = np.asarray(series, dtype=float)
    series = series[~np.isnan(series)]
    if len(series) <= max_lag + 1 or acorr_ljungbox is None:
        return np.nan

    try:
        result = acorr_ljungbox(series, lags=np.arange(1, max_lag + 1), return_df=True)
        p_values = result["lb_pvalue"].values
        return float(-np.sum(np.log(p_values + 1e-8)))
    except Exception:
        return np.nan


def _make_windows(series, target_length, window_stride):
    n = len(series)
    if n < target_length:
        return None
    n_windows = (n - target_length) // window_stride + 1
    return np.stack(
        [
            series[i * window_stride : i * window_stride + target_length]
            for i in range(n_windows)
        ],
        axis=0,
    )


def _best_h_for_channel(series, target_length, window_stride, h_values, dist2, max_lag):
    windows = _make_windows(series, target_length, window_stride)
    if windows is None:
        return float(np.median(h_values)), np.nan

    scores = []
    for h in h_values:
        residuals = _gaussian_residuals(windows, h, dist2)
        window_scores = np.asarray([_ljung_box_score(r, max_lag) for r in residuals], dtype=float)
        scores.append(np.nan if np.all(np.isnan(window_scores)) else np.nanmean(window_scores))

    scores = np.asarray(scores, dtype=float)
    if np.all(np.isnan(scores)):
        return float(h_values[0]), np.nan

    best_idx = int(np.nanargmin(scores))
    return float(h_values[best_idx]), float(scores[best_idx])


def _best_h_record(channel_idx, channel_name, train_scaled, target_length, window_stride, h_values, dist2, max_lag):
    best_h, best_score = _best_h_for_channel(
        train_scaled[:, channel_idx],
        target_length,
        window_stride,
        h_values,
        dist2,
        max_lag,
    )
    return {
        "channel": channel_name,
        "channel_idx": channel_idx,
        "best_h_train": best_h,
        "best_fisher_score_train": best_score,
    }


def _cache_key(args):
    return args.data_path


def resolve_sobolev_h_list(args, train_data=None):
    cache_path = getattr(args, "h_cache_path", None) or "./sobolev_h_cache.json"
    key = _cache_key(args)

    if os.path.exists(cache_path):
        with open(cache_path, "r") as f:
            cache = json.load(f)
    else:
        cache = {}

    if key in cache:
        print(f"[Sobolev h] Loaded cached h from {cache_path}: dataset={key}")
        return cache[key]

    train_scaled, channel_names = _train_matrix_from_dataset(train_data)
    if train_scaled is None:
        raise FileNotFoundError(
            f"Sobolev h cache miss for dataset={key}. Run training first or provide train_data to compute h."
        )

    print(f"[Sobolev h] Cache miss, computing train-only h from data_provider train_data: dataset={key}")
    target_length = getattr(args, "h_target_length", 96)
    h_min = getattr(args, "h_min", 0.1)
    h_max = getattr(args, "h_max", 20.0)
    h_step = getattr(args, "h_step", 0.1)
    fixed_lag = getattr(args, "h_fixed_lag", 24)
    n_jobs = getattr(args, "h_n_jobs", 1)
    window_stride = getattr(args, "h_window_stride", 96)

    h_values = np.arange(h_min, h_max, h_step)
    max_lag = min(fixed_lag, target_length - 1)
    grid = np.arange(target_length)
    dist2 = torch.tensor((grid[:, None] - grid[None, :]) ** 2, dtype=torch.float32)

    if n_jobs != 1 and Parallel is not None:
        records = Parallel(n_jobs=n_jobs)(
            delayed(_best_h_record)(
                channel_idx,
                channel_name,
                train_scaled,
                target_length,
                window_stride,
                h_values,
                dist2,
                max_lag,
            )
            for channel_idx, channel_name in enumerate(channel_names)
        )
        records = sorted(records, key=lambda item: item["channel_idx"])
    else:
        records = [
            _best_h_record(channel_idx, channel_name, train_scaled, target_length, window_stride, h_values, dist2, max_lag)
            for channel_idx, channel_name in enumerate(channel_names)
        ]

    h_list = [round(float(record["best_h_train"]), 2) for record in records]

    if len(h_list) != args.enc_in:
        raise ValueError(f"Computed {len(h_list)} h values, but enc_in is {args.enc_in}")

    cache[key] = h_list
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(cache, f, indent=4)

    print(f"[Sobolev h] Saved computed h to {cache_path}: dataset={key}")
    return h_list
