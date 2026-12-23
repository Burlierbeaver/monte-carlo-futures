import argparse
from pathlib import Path

import pandas as pd

from . import backtest
from .simulate import DAYS, MODELS, simulate, summary


def main(argv=None):
    ap = argparse.ArgumentParser(description="Simulate a stock's possible futures.")
    ap.add_argument("--prices", default="data/prices.csv", help="CSV: a date column, then one column per ticker")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("simulate")
    s.add_argument("ticker")
    s.add_argument("--model", choices=MODELS, default="student-t")
    s.add_argument("--paths", type=int, default=100_000)
    s.add_argument("--days", type=int, default=DAYS)
    s.add_argument("--annual-return", type=float, default=0.0, help="assumed expected return, 0.07 = 7%%")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--plot", help="write a .png, or a .gif animation")
    b = sub.add_parser("backtest")
    b.add_argument("--horizon", type=int, default=21)
    a = ap.parse_args(argv)

    prices = pd.read_csv(a.prices, index_col=0, parse_dates=True)
    if a.cmd == "backtest":
        r = backtest.run(prices, horizon=a.horizon)
        print(f"{len(r) // r.model.nunique():,} forecasts, {a.horizon} trading days ahead")
        print("share of outcomes inside each band (ideal = the column header)")
        print(backtest.coverage(r).to_string(float_format="{:.1%}".format))
        return
    if a.ticker not in prices:
        ap.error(f"{a.ticker} is not in {a.prices}")
    p = prices[a.ticker].dropna()
    paths = simulate(p.to_numpy(), a.days, a.paths, a.model, a.annual_return, a.seed)
    r = summary(paths)
    print(f"{a.ticker} from {p.index[-1]:%Y-%m-%d}, {a.days} days, {a.paths:,} paths, {a.model}")
    print(f"  start ${r['start']:.2f}   median ${r['median']:.2f}   5%-95% ${r['p05']:.2f} to ${r['p95']:.2f}")
    print(f"  chance of a loss {r['prob_loss']:.1%}   95% VaR {r['var']:.1%}   95% CVaR {r['cvar']:.1%}")
    if a.plot:
        from .plot import fan

        Path(a.plot).parent.mkdir(parents=True, exist_ok=True)
        fan(paths, f"{a.ticker}, next {a.days} trading days", a.plot, animate=a.plot.endswith(".gif"))
        print("  wrote", a.plot)


if __name__ == "__main__":
    main()
