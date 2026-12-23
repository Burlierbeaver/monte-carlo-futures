"""Did the simulated ranges contain what really happened?

At each non-overlapping date the model sees only the previous `lookback` days,
simulates `horizon` days ahead, and is scored on the realised price.
"""
import numpy as np
import pandas as pd

from .simulate import MODELS, simulate

BANDS = (0.50, 0.80, 0.90, 0.98)


def run(prices: pd.DataFrame, lookback=252, horizon=21, n=4000, models=MODELS, seed=0):
    """One row per ticker, date and model with the percentile the outcome landed on."""
    rows = []
    for j, ticker in enumerate(prices.columns):
        p = prices[ticker].to_numpy()
        for t in range(lookback, len(p) - horizon, horizon):
            window = p[t - lookback : t + 1]
            for model in models:
                end = simulate(window, horizon, n, model, seed=seed + 1000 * j + t)[:, -1]
                rows.append((ticker, prices.index[t], model, (end < p[t + horizon]).mean()))
    return pd.DataFrame(rows, columns=["ticker", "date", "model", "pit"])


def coverage(result: pd.DataFrame):
    """Share of outcomes inside each central band. A perfect model matches the header."""
    out = {}
    for model, g in result.groupby("model", sort=False):
        out[model] = {b: ((g.pit - 0.5).abs() <= b / 2).mean() for b in BANDS}
    return pd.DataFrame(out).T
