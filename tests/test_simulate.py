import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from mcfutures.backtest import coverage, run
from mcfutures.simulate import MODELS, log_returns, simulate, summary


@pytest.fixture
def prices():
    r = np.random.default_rng(1).normal(0, 0.015, 600)
    return 100 * np.exp(np.r_[0, np.cumsum(r)])


@pytest.mark.parametrize("model", MODELS)
def test_mean_matches_assumed_return(prices, model):
    paths = simulate(prices, 252, 60_000, model, annual_return=0.08)
    assert paths[:, -1].mean() / prices[-1] == pytest.approx(1.08, abs=0.01)


@pytest.mark.parametrize("model", MODELS)
def test_volatility_is_preserved(prices, model):
    paths = simulate(prices, 60, 20_000, model)
    got = np.diff(np.log(paths), axis=1).std()
    assert got == pytest.approx(log_returns(prices).std(ddof=1), rel=0.03)


def test_gbm_prices_a_call_like_black_scholes(prices):
    s, k = prices[-1], prices[-1] * 1.05
    v = log_returns(prices).std(ddof=1) * np.sqrt(252)
    end = simulate(prices, 252, 200_000, "gbm")[:, -1]
    d1 = np.log(s / k) / v + v / 2
    exact = s * norm.cdf(d1) - k * norm.cdf(d1 - v)
    assert np.maximum(end - k, 0).mean() == pytest.approx(exact, rel=0.02)


def test_seed_is_reproducible_and_start_is_last_price(prices):
    a, b = (simulate(prices, 10, 50, seed=3) for _ in range(2))
    assert np.array_equal(a, b)
    assert np.allclose(a[:, 0], prices[-1])


def test_cvar_is_at_least_var(prices):
    s = summary(simulate(prices, 60, 20_000))
    assert s["cvar"] >= s["var"] > 0


def test_bad_prices_are_rejected():
    with pytest.raises(ValueError):
        log_returns([1.0] * 40 + [np.nan])


def test_backtest_never_sees_the_future():
    rng = np.random.default_rng(0)
    p = 50 * np.exp(np.cumsum(rng.normal(0, 0.01, 400)))
    f = lambda x: run(pd.DataFrame({"A": x}), lookback=252, horizon=21, n=200, models=("gbm",))
    changed = p.copy()
    changed[252 + 22 :] *= 3  # everything after the first forecast is scored
    assert f(p).pit.iloc[0] == f(changed).pit.iloc[0]


def test_coverage_is_right_when_the_model_is_true():
    rng = np.random.default_rng(5)
    df = pd.DataFrame(50 * np.exp(np.cumsum(rng.normal(0, 0.01, (1300, 12)), axis=0)))
    c = coverage(run(df, n=1000, models=("gbm",)))
    assert c.loc["gbm", 0.90] == pytest.approx(0.90, abs=0.04)
