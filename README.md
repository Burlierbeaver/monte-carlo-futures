# monte-carlo-futures

Simulates 100,000 possible futures of a stock, then checks against real history whether the odds were right.

![100,000 simulated futures](docs/aapl.gif)

## Run it

```bash
pip install -e .
monte-carlo-futures simulate AAPL --plot out/aapl.gif
monte-carlo-futures simulate AAPL --model bootstrap --days 63 --annual-return 0.07
monte-carlo-futures backtest
```

```
AAPL from 2018-02-07, 252 days, 100,000 paths, student-t
  start $159.54   median $155.43   5%-95% $106.18 to $227.04
  chance of a loss 54.5%   95% VaR 33.4%   95% CVaR 39.4%
```

VaR is the loss passed only 5% of the time. CVaR is the average loss in those cases.

The expected return is an input, and defaults to zero, because a few years of prices say very little about it. With a zero average return, slightly more than half of paths end lower: a few big winners balance many smaller losers.

## Models

| Model | Daily moves |
|---|---|
| `gbm` | normal distribution, the textbook choice |
| `student-t` | fat tails, same volatility |
| `bootstrap` | blocks of 10 real past days, reshuffled |

## Were the odds right?

The backtest makes 2,256 one-month forecasts across 48 stocks. Each uses only the previous year of prices. If a model is well calibrated, 90% of outcomes land inside its 90% range.

| Range | 50% | 80% | 90% | 98% |
|---|---|---|---|---|
| `gbm` | 54.5% | 83.6% | 91.7% | 97.4% |
| `student-t` | 52.6% | 82.1% | 91.3% | **97.9%** |
| `bootstrap` | **50.3%** | **79.9%** | **89.7%** | 96.5% |

The normal model's ranges are a little too wide in the middle and too narrow at the extremes. The bootstrap is closest for everyday ranges, and fat tails are closest for rare moves.

Stocks move together, so these forecasts are not independent and small gaps between models may be noise.

## Data

`data/prices.csv` holds real daily closes for 48 US stocks, February 2013 to February 2018, from the [plotly/datasets](https://github.com/plotly/datasets) copy of the S&P 500 five-year dataset. Dividends are not included. Use `--prices` for your own file: a date column, then one column per ticker.

## Tests

`pip install -e ".[dev]" && pytest`. One test checks simulated option prices against the Black-Scholes formula.

Not investment advice.
