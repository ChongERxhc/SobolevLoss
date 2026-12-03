import numpy as np


def _as_forecast_series(pred, true):
    """Validate public forecast arrays and place time on the final axis."""
    pred = np.asarray(pred, dtype=np.float32)
    true = np.asarray(true, dtype=np.float32)
    if pred.ndim != 3 or true.ndim != 3:
        raise ValueError(f"Expected 3-D forecast arrays, got pred={pred.shape}, true={true.shape}")
    if pred.shape != true.shape:
        raise ValueError(f"pred shape {pred.shape} does not match true shape {true.shape}")
    if pred.shape[1] < 2:
        raise ValueError("Local trajectory metrics require at least two forecast steps")
    return np.moveaxis(pred, 1, -1), np.moveaxis(true, 1, -1)


def _mean_pearson(pred, true):
    pred = pred - pred.mean(axis=-1, keepdims=True)
    true = true - true.mean(axis=-1, keepdims=True)
    denominator = np.sqrt(np.sum(pred ** 2, axis=-1) * np.sum(true ** 2, axis=-1))
    correlation = np.divide(
        np.sum(pred * true, axis=-1), denominator,
        out=np.zeros_like(denominator), where=denominator > 0,
    )
    return float(correlation.mean())


def _batched_dtw_tdi(pred, true, batch_size=2048):
    """Compute the DILATE DTW/TDI pair used by local-trend analysis."""
    pred = pred.reshape(-1, pred.shape[-1])
    true = true.reshape(-1, true.shape[-1])
    length = pred.shape[-1]
    dtw_values, tdi_values = [], []
    for start in range(0, len(pred), batch_size):
        x = pred[start:start + batch_size]
        y = true[start:start + batch_size]
        size = len(x)
        cost = np.full((size, length + 1), np.inf)
        distortion = np.zeros((size, length + 1), dtype=np.float32)
        cost[:, 0] = 0.0
        for i in range(1, length + 1):
            previous_cost = cost.copy()
            previous_distortion = distortion.copy()
            cost[:, 0] = np.inf
            for j in range(1, length + 1):
                candidates = np.stack((previous_cost[:, j - 1], previous_cost[:, j], cost[:, j - 1]), axis=1)
                choice = candidates.argmin(axis=1)
                rows = np.arange(size)
                predecessor_distortion = np.where(
                    choice == 0, previous_distortion[:, j - 1],
                    np.where(choice == 1, previous_distortion[:, j], distortion[:, j - 1]),
                )
                cost[:, j] = candidates[rows, choice] + (x[:, i - 1] - y[:, j - 1]) ** 2
                distortion[:, j] = predecessor_distortion + (i - j) ** 2
        dtw_values.append(cost[:, length])
        tdi_values.append(distortion[:, length] / length ** 2)
    return float(np.concatenate(dtw_values).mean()), float(np.concatenate(tdi_values).mean())


def local_trend_metrics(pred, true):
    """Return exact DTW, TDI, and PCC for ``(samples, time, variables)`` arrays."""
    pred, true = _as_forecast_series(pred, true)
    dtw, tdi = _batched_dtw_tdi(pred, true)
    return {"dtw": dtw, "tdi": tdi, "pcc": _mean_pearson(pred, true)}


def RSE(pred, true):
    return np.sqrt(np.sum((true - pred) ** 2)) / np.sqrt(np.sum((true - true.mean()) ** 2))


def CORR(pred, true):
    true_centered = true - true.mean(0)
    pred_centered = pred - pred.mean(0)
    numerator = (true_centered * pred_centered).sum(0)
    denominator = np.sqrt((true_centered ** 2).sum(0) * (pred_centered ** 2).sum(0))
    corr = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    return corr.mean(-1)


def MAE(pred, true):
    return np.mean(np.abs(pred - true))


def MSE(pred, true):
    return np.mean((pred - true) ** 2)


def RMSE(pred, true):
    return np.sqrt(MSE(pred, true))


def MAPE(pred, true):
    return np.mean(np.abs((pred - true) / true))


def MSPE(pred, true):
    return np.mean(np.square((pred - true) / true))


def MRE(pred, true):
    return np.mean(np.abs((pred - true) / true))


def metric(pred, true):
    mae = MAE(pred, true)
    mse = MSE(pred, true)
    rmse = RMSE(pred, true)
    mape = MAPE(pred, true)
    mspe = MSPE(pred, true)
    mre = MRE(pred, true)

    return mae, mse, rmse, mape, mspe, mre
