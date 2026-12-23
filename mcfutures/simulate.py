"""Three ways to simulate daily log returns.

gbm        normal shocks (the textbook model)
student-t  fat-tailed shocks, rescaled to the same volatility
bootstrap  resamples blocks of real past days, keeping short bursts of volatility
"""
import numpy as np

MODELS = ("gbm", "student-t", "bootstrap")
DAYS = 252


def log_returns(prices):
    p = np.asarray(prices, dtype=float)
    if p.ndim != 1 or len(p) < 30:
        raise ValueError("need at least 30 prices")
    if not np.all(np.isfinite(p)) or np.any(p <= 0):
        raise ValueError("prices must be positive and have no gaps")
    return np.diff(np.log(p))


def shocks(returns, days, n, model, rng, df=4, block=10):
    """n x days zero-mean daily log-return shocks with the sample's volatility."""
    sigma = returns.std(ddof=1)
    if model == "gbm":
        return rng.standard_normal((n, days), dtype=np.float32) * np.float32(sigma)
    if model == "student-t":
        if df <= 2:
            raise ValueError("df must be above 2 for finite variance")
        t = rng.standard_t(df, (n, days)).astype(np.float32)
        return t * np.float32(sigma / np.sqrt(df / (df - 2)))
    if model == "bootstrap":
        centred = (returns - returns.mean()).astype(np.float32)
        k = -(-days // block)
        starts = rng.integers(0, len(centred), (n, k, 1))
        idx = (starts + np.arange(block)) % len(centred)  # circular blocks
        return centred[idx.reshape(n, -1)[:, :days]]
    raise ValueError(f"unknown model {model!r}; choose from {MODELS}")


def simulate(prices, days=DAYS, n=100_000, model="gbm", annual_return=0.0, seed=0, **kw):
    """Return an n x (days+1) float32 array of prices starting at the last price.

    annual_return is an explicit assumption: the expected simple return per year.
    A few years of history says very little about it, so it is not estimated.
    """
    r = log_returns(prices)
    rng = np.random.default_rng(seed)
    x = shocks(r, days, n, model, rng, **kw)
    # Subtracting half the variance keeps E[S_T] = S_0 * (1 + annual_return)^(T/252).
    x += np.float32(np.log1p(annual_return) / DAYS - r.var(ddof=1) / 2)
    np.cumsum(x, axis=1, out=x)
    out = np.empty((n, days + 1), dtype=np.float32)
    out[:, 0] = prices[-1]
    np.exp(x, out=x)
    out[:, 1:] = x * np.float32(prices[-1])
    return out


def summary(paths, level=0.95):
    s0 = float(paths[0, 0])
    end = paths[:, -1].astype(float)
    ret = end / s0 - 1
    cut = np.quantile(ret, 1 - level)
    return {
        "start": s0,
        "mean": end.mean(),
        "median": np.median(end),
        "p05": np.quantile(end, 0.05),
        "p95": np.quantile(end, 0.95),
        "prob_loss": (ret < 0).mean(),
        "var": -cut,                       # loss exceeded (1-level) of the time
        "cvar": -ret[ret <= cut].mean(),   # average loss in those cases
    }
