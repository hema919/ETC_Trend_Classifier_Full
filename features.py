"""
Technical indicator feature engineering for crypto price series.

All outputs are normalized so every feature lives in [-1, 1] or [0, 1],
making them safe to concatenate as model inputs without further scaling.
"""

import numpy as np


def _ema(prices: np.ndarray, period: int) -> np.ndarray:
    alpha = 2.0 / (period + 1)
    out = np.empty_like(prices, dtype=float)
    out[0] = prices[0]
    for i in range(1, len(prices)):
        out[i] = alpha * prices[i] + (1.0 - alpha) * out[i - 1]
    return out


def _rsi(prices: np.ndarray, period: int = 14) -> np.ndarray:
    """Wilder RSI normalized to [0, 1]."""
    delta = np.diff(prices, prepend=prices[0])
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    avg_g = np.zeros(len(prices), dtype=float)
    avg_l = np.zeros(len(prices), dtype=float)
    if len(prices) > period:
        avg_g[period] = gain[1:period + 1].mean()
        avg_l[period] = loss[1:period + 1].mean()
        for i in range(period + 1, len(prices)):
            avg_g[i] = (avg_g[i - 1] * (period - 1) + gain[i]) / period
            avg_l[i] = (avg_l[i - 1] * (period - 1) + loss[i]) / period
    rs = np.where(avg_l < 1e-10, 100.0, avg_g / (avg_l + 1e-10))
    rsi_vals = 100.0 - 100.0 / (1.0 + rs)
    rsi_vals[:period] = 50.0  # neutral before enough history
    return rsi_vals / 100.0


def _macd(prices: np.ndarray, fast: int = 12, slow: int = 26, signal: int = 9):
    """MACD line and signal line normalized by mean price to [-1, 1]."""
    macd_line = _ema(prices, fast) - _ema(prices, slow)
    signal_line = _ema(macd_line, signal)
    scale = prices.mean() + 1e-10
    clip = 0.1
    return (np.clip(macd_line / scale, -clip, clip) / clip,
            np.clip(signal_line / scale, -clip, clip) / clip)


def _bollinger(prices: np.ndarray, period: int = 20, num_std: float = 2.0) -> np.ndarray:
    """Price position within Bollinger Bands, in [0, 1]."""
    result = np.full(len(prices), 0.5, dtype=float)
    for i in range(period - 1, len(prices)):
        w = prices[i - period + 1:i + 1]
        mean, std = w.mean(), w.std()
        if std > 0:
            result[i] = (prices[i] - (mean - num_std * std)) / (2 * num_std * std)
    return np.clip(result, 0.0, 1.0)


def compute_features(prices: np.ndarray) -> np.ndarray:
    """
    Compute a 7-feature normalized matrix from a 1-D close-price array.

    Columns
    -------
    0  close_norm   – MinMax-normalized close price            [0, 1]
    1  log_returns  – clipped log returns                      [-1, 1]
    2  rsi          – Wilder RSI(14)                           [0, 1]
    3  macd         – MACD line / mean_price                   [-1, 1]
    4  macd_signal  – MACD signal / mean_price                 [-1, 1]
    5  bb_position  – Bollinger Band position                  [0, 1]
    6  ema_ratio    – (EMA10/EMA50 - 1) clipped               [-1, 1]
    """
    prices = prices.astype(float)
    p_min, p_max = prices.min(), prices.max()
    close_norm = (prices - p_min) / (p_max - p_min + 1e-10)

    log_ret = np.diff(np.log(prices + 1e-10), prepend=np.log(prices[0] + 1e-10))
    log_ret = np.clip(log_ret, -0.1, 0.1) / 0.1

    rsi_vals = _rsi(prices)
    macd_line, macd_sig = _macd(prices)
    bb_pos = _bollinger(prices)
    ema_ratio = np.clip((_ema(prices, 10) / (_ema(prices, 50) + 1e-10)) - 1.0,
                        -0.1, 0.1) / 0.1

    return np.stack(
        [close_norm, log_ret, rsi_vals, macd_line, macd_sig, bb_pos, ema_ratio],
        axis=1,
    ).astype(np.float32)
