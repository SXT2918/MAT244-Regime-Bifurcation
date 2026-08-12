"""
Data pipeline for the regime-switching volatility project (MAT244 final report).

Builds, from daily index returns:
  * log returns r_t
  * annualized rolling realized volatility  sigma_t  (default 20-day window)
  * a drawdown-based market stress proxy    D_t      (rolling peak drawdown)

Data source note
----------------
The proposal specifies daily S&P 500 prices from Yahoo Finance (^GSPC).
Yahoo is not reachable from this environment, so we use the Ken French
daily market factor file (value-weighted total US market return,
Mkt-RF + RF, in percent), which tracks the S&P 500 almost exactly.
To swap in Yahoo data, replace `load_market_returns()` with a loader that
computes log returns from ^GSPC adjusted closes; everything downstream
is unchanged.
"""

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def load_market_returns(path="data/ff_daily.csv", start="1990-01-01", end="2024-12-31"):
    """Return a Series of daily log returns r_t.

    The Ken French file stores simple returns in percent; the market's
    total simple return is Mkt-RF + RF.  We convert to log returns via
    r_t = ln(1 + R_t).
    """
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    simple = (df["Mkt-RF"] + df["RF"]) / 100.0
    logret = np.log1p(simple)
    logret = logret.loc[start:end]
    logret.name = "logret"
    return logret


def realized_volatility(logret, window=20, annualize=True):
    """Rolling realized volatility: stdev of log returns over `window` days,
    annualized by sqrt(252)."""
    vol = logret.rolling(window).std()
    if annualize:
        vol = vol * np.sqrt(TRADING_DAYS)
    vol.name = f"rv{window}"
    return vol


def drawdown_stress(logret, window=125):
    """Market stress proxy: rolling drawdown of the (log) index level.

    D_t = max_{t-window <= u <= t} L_u  -  L_t   where  L_t = sum of log returns.
    D_t >= 0; larger values mean the market is further below its recent peak.
    """
    level = logret.cumsum()
    peak = level.rolling(window, min_periods=1).max()
    dd = peak - level
    dd.name = f"dd{window}"
    return dd


def build_dataset(vol_window=20, stress_window=125,
                  path="data/ff_daily.csv", start="1990-01-01", end="2024-12-31"):
    """Assemble the aligned dataset used for fitting and validation."""
    r = load_market_returns(path, start, end)
    out = pd.DataFrame({
        "logret": r,
        "level": r.cumsum(),
        "rv": realized_volatility(r, vol_window),
        "stress": drawdown_stress(r, stress_window),
    }).dropna()
    return out


if __name__ == "__main__":
    for w in (10, 20, 60):
        d = build_dataset(vol_window=w)
        print(f"window={w:3d}: {len(d)} obs, "
              f"vol mean={d.rv.mean():.3f}, median={d.rv.median():.3f}, "
              f"q05={d.rv.quantile(0.05):.3f}, q95={d.rv.quantile(0.95):.3f}, "
              f"max={d.rv.max():.3f}")
    d = build_dataset()
    d.to_csv("data/dataset.csv")
    print("\nsaved data/dataset.csv", d.index.min().date(), "->", d.index.max().date())
    print(d.loc["2020-02-01":"2020-04-30", ["rv", "stress"]].describe())
