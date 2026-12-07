"""Forecasting models (naive, seasonal naive, Holt-Winters, Fourier regression), rolling-origin backtests,
residual-based anomaly detection with robust z-scores, CUSUM level-shift detection and grouped alerts."""
from __future__ import annotations

import io
import itertools
from datetime import date, timedelta

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

MODELS = {
    "naive": "Naive: tomorrow = today",
    "seasonal_naive": "Seasonal naive: same weekday last week",
    "holt_winters": "Holt-Winters: exponential smoothing of level, trend and weekly season",
    "fourier_regression": "Ridge regression on trend + weekly/yearly Fourier terms",
}
Z = 1.96  # 95% interval


def sample_series(days: int = 730) -> dict:
    """Synthetic daily orders: trend + weekly + yearly seasonality + noise, with labelled injected anomalies."""
    rng = np.random.default_rng(3)
    t = np.arange(days)
    weekly = np.array([20, 35, 30, 25, 40, -60, -90])[(t + 2) % 7]  # 2025-01-01 is a Wednesday
    y = 1000 + 0.4 * t + weekly + 120 * np.sin(2 * np.pi * (t - 80) / 365.25) + rng.normal(0, 22, days)
    labels = np.zeros(days, dtype=bool)
    for i, delta in ((200, 380), (410, -320)):
        y[i] += delta
        labels[i] = True
    y[520:523] *= 0.45  # 3-day outage
    labels[520:523] = True
    y[650:] += 170  # level shift: new marketing channel
    labels[650] = True
    start = date(2025, 1, 1)
    return {"name": "Daily orders (synthetic)", "dates": [(start + timedelta(days=int(i))).isoformat() for i in t],
            "values": np.round(y, 1).tolist(), "labels": labels.tolist()}


def parse_csv(raw: bytes) -> dict:
    df = pd.read_csv(io.BytesIO(raw))
    date_col = next((c for c in df.columns if pd.to_datetime(df[c], errors="coerce", format="mixed").notna().mean() > 0.9
                     and not pd.api.types.is_numeric_dtype(df[c])), None)
    num_col = next((c for c in df.columns if c != date_col and pd.api.types.is_numeric_dtype(df[c])), None)
    if date_col is None or num_col is None:
        raise ValueError("CSV needs a date column and a numeric column.")
    df = df[[date_col, num_col]].dropna()
    df[date_col] = pd.to_datetime(df[date_col], format="mixed")
    df = df.sort_values(date_col).groupby(df[date_col].dt.date)[num_col].sum()
    df = df.reindex(pd.date_range(df.index.min(), df.index.max()).date)
    imputed = df.isna().tolist()
    df = df.ffill()  # forward-fill: no future values leak into backtest training windows
    if not 30 <= len(df) <= 5000:
        raise ValueError(f"Need between 30 and 5000 days of data, got {len(df)}.")
    return {"name": f"{num_col} (uploaded)", "dates": [d.isoformat() for d in df.index], "values": df.astype(float).tolist(),
            "imputed": imputed}


def _holt_winters_fit(y: np.ndarray, m: int, a: float, b: float, g: float):
    level, trend = y[:m].mean(), (y[m:2 * m].mean() - y[:m].mean()) / m
    season = list(y[:m] - level)
    fitted = np.empty(len(y))
    for i, v in enumerate(y):
        s = season[i % m] if i >= m else season[i]
        fitted[i] = level + trend + s
        prev = level
        level = a * (v - s) + (1 - a) * (level + trend)
        trend = b * (level - prev) + (1 - b) * trend
        season[i % m] = g * (v - level) + (1 - g) * s
    return fitted, level, trend, season


def _holt_winters(y: np.ndarray, h: int, m: int = 7):
    """Additive Holt-Winters; smoothing constants picked by grid search on one-step-ahead squared error."""
    grid = itertools.product((0.1, 0.3, 0.5), (0.01, 0.05), (0.05, 0.2))
    best = min(grid, key=lambda p: float(np.mean((y[2 * m:] - _holt_winters_fit(y, m, *p)[0][2 * m:]) ** 2)))
    fitted, level, trend, season = _holt_winters_fit(y, m, *best)
    n = len(y)
    pred = np.array([level + (k + 1) * trend + season[(n + k) % m] for k in range(h)])
    return fitted, pred, {"alpha": best[0], "beta": best[1], "gamma": best[2]}


def _fourier(t: np.ndarray, yearly: bool = True) -> np.ndarray:
    cols = [t / 365.25]
    for period, k in ((7, 3), (365.25, 4))[:2 if yearly else 1]:
        for j in range(1, k + 1):
            cols += [np.sin(2 * np.pi * j * t / period), np.cos(2 * np.pi * j * t / period)]
    return np.column_stack(cols)


def _fourier_regression(y: np.ndarray, h: int):
    t = np.arange(len(y) + h, dtype=float)
    X = _fourier(t, yearly=len(y) >= 365)  # yearly terms need a full year, or they extrapolate short dips
    model = Ridge(alpha=1e-3).fit(X[:len(y)], y)
    pred = model.predict(X[len(y):]) if h else np.empty(0)
    return model.predict(X[:len(y)]), pred, {"features": X.shape[1]}


def fit_predict(y: np.ndarray, model: str, h: int, m: int = 7):
    """Return (in-sample one-step fitted values, h-step forecast, model params)."""
    if model == "naive":
        return np.r_[y[0], y[:-1]], np.repeat(y[-1], h), {}
    if model == "seasonal_naive":
        fitted = np.r_[y[:m], y[:-m]]
        return fitted, np.array([y[len(y) - m + (k % m)] for k in range(h)]), {"period": m}
    if model == "holt_winters":
        return _holt_winters(y, h, m)
    if model == "fourier_regression":
        return _fourier_regression(y, h)
    raise ValueError(f"Unknown model '{model}'. Choose one of {', '.join(MODELS)}.")


def forecast(dates: list[str], values: list[float], model: str, horizon: int) -> dict:
    y = np.asarray(values, dtype=float)
    fitted, pred, params = fit_predict(y, model, horizon)
    resid = (y - fitted)[14:]
    sd = float(np.std(resid)) if len(resid) else 0.0
    widen = np.sqrt(np.arange(1, horizon + 1)) if model in ("naive", "seasonal_naive", "holt_winters") else np.ones(horizon)
    last = date.fromisoformat(dates[-1])
    return {"model": model, "params": params, "residual_sd": round(sd, 3),
            "dates": [(last + timedelta(days=k + 1)).isoformat() for k in range(horizon)],
            "forecast": np.round(pred, 2).tolist(),
            "lower": np.round(pred - Z * sd * widen, 2).tolist(), "upper": np.round(pred + Z * sd * widen, 2).tolist(),
            "fitted": np.round(fitted, 2).tolist()}


def metrics(actual: np.ndarray, pred: np.ndarray, scale: float) -> dict:
    err = actual - pred
    nonzero = np.abs(actual) > 1e-9
    return {"mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2))),
            "mape": float(np.mean(np.abs(err[nonzero] / actual[nonzero])) * 100) if nonzero.any() else None,
            "smape": float(np.mean(2 * np.abs(err) / (np.abs(actual) + np.abs(pred) + 1e-9)) * 100),
            "mase": float(np.mean(np.abs(err)) / scale) if scale else None}


def backtest(values: list[float], horizon: int, folds: int = 4) -> dict:
    """Rolling-origin evaluation: train on everything before each cutoff, forecast the next `horizon` days."""
    y = np.asarray(values, dtype=float)
    if len(y) < horizon * folds + 60:
        raise ValueError(f"Need at least {horizon * folds + 60} points for {folds} folds of {horizon} days.")
    scale = float(np.mean(np.abs(y[7:] - y[:-7])))  # MASE denominator: in-sample seasonal-naive error
    cutoffs = [len(y) - horizon * (folds - i) for i in range(folds)]
    out = []
    for name in MODELS:
        actual, pred = [], []
        for c in cutoffs:
            actual.append(y[c:c + horizon])
            pred.append(fit_predict(y[:c], name, horizon)[1])
        m = metrics(np.concatenate(actual), np.concatenate(pred), scale)
        out.append({"model": name, **{k: (round(v, 3) if v is not None else None) for k, v in m.items()}})
    out.sort(key=lambda r: r["mae"])
    return {"horizon": horizon, "folds": folds, "cutoffs": cutoffs, "results": out, "best": out[0]["model"]}


def cusum(resid: np.ndarray, k: float = 0.5, h: float = 10.0, clip: float = 3.0,
          valid: np.ndarray | None = None) -> list[dict]:
    """Two-sided CUSUM on robust-standardized residuals: accumulates small persistent deviations to catch level
    shifts. Clipping each step to +-clip means one-day spikes can't trigger it; only several shifted days can.
    Invalid steps (filled-in days) are excluded from the scale. Short gaps (<= 2 days, e.g. weekends of a
    weekday-only metric) hold the evidence; longer gaps contribute zero, so evidence decays across outages."""
    valid = np.ones(len(resid), dtype=bool) if valid is None else valid
    hold = np.zeros(len(resid), dtype=bool)
    i = 0
    while i < len(resid):
        j = i
        while j < len(resid) and not valid[j]:
            j += 1
        hold[i:j] = 0 < j - i <= 2
        i = max(j, i + 1)
    obs = resid[valid] if valid.any() else resid
    center = np.median(obs)
    scale = 1.4826 * np.median(np.abs(obs - center)) or float(np.std(obs)) or 1.0
    z = np.where(valid, np.clip((resid - center) / scale, -clip, clip), 0.0)
    pos = neg = 0.0
    start_pos = start_neg = 0
    shifts = []
    for i, v in enumerate(z):
        if hold[i]:
            continue
        if pos == 0:
            start_pos = i
        if neg == 0:
            start_neg = i
        pos, neg = max(0.0, pos + v - k), max(0.0, neg - v - k)
        if (pos > h or neg > h) and (not shifts or i - shifts[-1]["detected_at"] > 14):
            shifts.append({"index": start_pos if pos > h else start_neg, "detected_at": i,
                           "direction": "up" if pos > h else "down"})
        if pos > h or neg > h:
            pos = neg = 0.0
    return shifts


def detect_anomalies(dates: list[str], values: list[float], threshold: float = 3.5, window: int = 28,
                     imputed: list[bool] | None = None) -> dict:
    """Fit the seasonal baseline, then flag days whose residual is far from the recent residuals (robust z-score
    with median/MAD so the anomalies themselves don't inflate the threshold). Consecutive flags become one alert."""
    y = np.asarray(values, dtype=float)
    expected = fit_predict(y, "fourier_regression", 0)[0]
    resid = y - expected
    floor = 0.01 * float(np.std(y)) or 1e-9  # near-perfect fits shouldn't turn tiny bias into alerts
    z = np.zeros(len(y))
    for i in range(len(y)):
        hist = resid[max(0, i - window):i] if i >= 14 else resid[:window]
        med = np.median(hist)
        mad = max(1.4826 * np.median(np.abs(hist - med)), floor)
        z[i] = (resid[i] - med) / mad
    gap = np.asarray(imputed if imputed and len(imputed) == len(y) else [False] * len(y), dtype=bool)
    flags = (np.abs(z) > threshold) & ~gap  # filled-in days are not observations
    alerts = []
    i = 0
    while i < len(y):
        if not flags[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(y) and flags[j + 1]:
            j += 1
        peak = i + int(np.argmax(np.abs(z[i:j + 1])))
        sev = abs(z[peak])
        alerts.append({"start": dates[i], "end": dates[j], "days": j - i + 1, "peak": dates[peak],
                       "actual": round(float(y[peak]), 2), "expected": round(float(expected[peak]), 2),
                       "z": round(float(z[peak]), 2), "direction": "spike" if z[peak] > 0 else "drop",
                       "severity": "critical" if sev > 2 * threshold else "warning"})
        i = j + 1
    # Week-over-week change removes the weekly pattern; a level shift shows as 7 shifted days, a spike as 1.
    shifts = [{**s, "date": dates[s["index"] + 7], "detected": dates[s["detected_at"] + 7]}
              for s in cusum(y[7:] - y[:-7], valid=~(gap[7:] | gap[:-7]))]
    return {"threshold": threshold, "window": window, "expected": np.round(expected, 2).tolist(),
            "z": np.round(z, 2).tolist(), "flags": flags.tolist(), "alerts": alerts, "level_shifts": shifts}


def score_detection(flags: list[bool], labels: list[bool], tolerance: int = 1) -> dict:
    """Event-level precision/recall against labelled anomalies (a hit within +-tolerance days counts)."""
    f, lab = np.asarray(flags), np.asarray(labels)
    near = lambda a, b: np.convolve(b, np.ones(2 * tolerance + 1), "same") > 0  # noqa: E731
    tp_pred = int((f & near(f, lab)).sum())
    tp_lab = int((lab & near(lab, f)).sum())
    precision = tp_pred / int(f.sum()) if f.sum() else 0.0
    recall = tp_lab / int(lab.sum()) if lab.sum() else 0.0
    return {"precision": round(precision, 3), "recall": round(recall, 3), "flagged": int(f.sum()), "labelled": int(lab.sum())}
