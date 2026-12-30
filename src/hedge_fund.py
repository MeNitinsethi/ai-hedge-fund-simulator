"""AI Hedge Fund Simulator - PAPER / SIMULATED ONLY.

Original code. Three rule-based analyst agents vote on SYNTHETIC prices.
No real market data, no broker, no orders, no investment advice, and no
promise or expectation of returns. Stdlib + numpy.
"""
from __future__ import annotations

import numpy as np

DISCLAIMER = (
    "PAPER / SIMULATED ONLY: synthetic prices and simulated money. "
    "No real orders, no investment advice, no return promises."
)


def synthetic_prices(seed: int = 42, days: int = 252, start: float = 100.0):
    """Seeded geometric random walk. Made-up data, on purpose."""
    if days < 30:
        raise ValueError("days must be at least 30 for the indicators")
    rng = np.random.default_rng(seed)
    daily_returns = rng.normal(loc=0.0004, scale=0.015, size=days)
    prices = start * np.cumprod(1.0 + daily_returns)
    return prices


def synthetic_sentiment(seed: int = 7, days: int = 252):
    """Seeded sentiment series in [-1, 1], smoothed like a slow crowd mood."""
    rng = np.random.default_rng(seed)
    raw = rng.normal(0.0, 1.0, size=days)
    kernel = np.ones(10) / 10.0
    smoothed = np.convolve(raw, kernel, mode="same")
    return np.tanh(smoothed)


def _moving_average(values, window: int):
    return np.convolve(values, np.ones(window) / window, mode="same")


def value_signal(prices) -> np.ndarray:
    """Buy when price sits below its long average (cheap), sell above."""
    long_avg = _moving_average(prices, 50)
    ratio = prices / long_avg
    return np.where(ratio < 0.98, 1, np.where(ratio > 1.02, -1, 0))


def momentum_signal(prices) -> np.ndarray:
    """Follow the trend: short average above long average means long."""
    short_avg = _moving_average(prices, 10)
    long_avg = _moving_average(prices, 50)
    return np.where(short_avg > long_avg, 1, np.where(short_avg < long_avg, -1, 0))


def sentiment_signal(sentiment) -> np.ndarray:
    """Contrarian at extremes: euphoria is a sell, panic is a buy."""
    return np.where(sentiment > 0.6, -1, np.where(sentiment < -0.6, 1, 0))


def ensemble_position(prices, sentiment) -> np.ndarray:
    """Majority vote of the three analysts, per day, in {-1, 0, +1}."""
    votes = value_signal(prices) + momentum_signal(prices) + sentiment_signal(sentiment)
    return np.sign(votes).astype(int)


def risk_metrics(daily_returns: np.ndarray, equity: np.ndarray) -> dict:
    """Standard risk numbers. Descriptive only - not a forecast."""
    volatility = float(np.std(daily_returns) * np.sqrt(252))
    mean = float(np.mean(daily_returns))
    sharpe = float(mean / np.std(daily_returns) * np.sqrt(252)) if np.std(daily_returns) > 0 else 0.0
    running_max = np.maximum.accumulate(equity)
    drawdown = equity / running_max - 1.0
    active = daily_returns[daily_returns != 0]
    win_rate = float(np.mean(active > 0)) if len(active) else 0.0
    return {
        "final_equity": round(float(equity[-1]), 2),
        "total_return_pct": round(float(equity[-1] / equity[0] - 1.0) * 100, 2),
        "annualised_volatility_pct": round(volatility * 100, 2),
        "sharpe_ratio": round(sharpe, 3),
        "max_drawdown_pct": round(float(drawdown.min()) * 100, 2),
        "win_rate_pct": round(win_rate * 100, 2),
        "active_days": int(len(active)),
    }


def run_simulation(seed: int = 42, days: int = 252, start_cash: float = 100.0) -> dict:
    """Full paper backtest. Position from yesterday earns today's return."""
    prices = synthetic_prices(seed=seed, days=days)
    sentiment = synthetic_sentiment(seed=seed + 1, days=days)
    position = ensemble_position(prices, sentiment)
    asset_returns = np.zeros(days)
    asset_returns[1:] = prices[1:] / prices[:-1] - 1.0
    strategy_returns = np.zeros(days)
    strategy_returns[1:] = position[:-1] * asset_returns[1:]  # no look-ahead
    equity = start_cash * np.cumprod(1.0 + strategy_returns)
    return {
        "disclaimer": DISCLAIMER,
        "prices": prices,
        "position": position,
        "equity": equity,
        "daily_returns": strategy_returns,
        "metrics": risk_metrics(strategy_returns, equity),
    }
