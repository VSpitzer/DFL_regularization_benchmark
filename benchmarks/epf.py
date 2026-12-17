"""Electricity price forecasting benchmark of Lago et al. (2021, Applied Energy 293:116983), hourly day-ahead prices of
five markets (BE, DE, FR, NP, PJM), Zenodo record 4624805 (CC BY 4.0), files Electricity_prices/<MARKET>.csv at the
repository root (or $EPF_DIR) with
columns Date, Price, Exogenous 1, Exogenous 2 (the two day-ahead exogenous forecasts: BE / FR: generation and load
forecast, DE: wind and zonal load, NP: grid load and wind, PJM: system and zonal load forecast).

Decision problem "epfy_<MARKET>_L<L>" (make_problem in pyepo_benchmark.py), one sample = one day:
  assets      the 12 two-hour delivery blocks, value = actual mean price of the block;
  peaking     a unit that can only run as one block of capacity L, value L x (actual daily mean price - marginal cost),
              the cost set at the 84th percentile of the training days' mean prices (profitable on ~1 day in 6);
  solver      LeveragedPortfolioSolver(12, 3, L): K = 3 lots, each one distinct block or a lot of the peaking unit.
Features (24 + 5, standardized on the training days): the two day-ahead exogenous forecasts aggregated
per two-hour block (12 + 12), day of week and week of year as sin / cos, holiday flag (python-holidays, if
installed; Norway for NP, USA for PJM; constant 0 otherwise).
Split: the last three years (3 x 364 days) of the market; training on the first two, validation and test on the
alternating weeks of the third (even weeks validation, odd weeks test). Regret: total regret over total optimal value.
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.join(os.path.dirname(HERE), "Electricity_prices")
DATA_DIR = os.environ.get("EPF_DIR", _ROOT_DIR)
MARKETS = ("BE", "DE", "FR", "NP", "PJM")
HOLIDAY_COUNTRY = {"BE": "BE", "DE": "DE", "FR": "FR", "NP": "NO", "PJM": "US"}
_cache = {}


def load_market(market, data_dir=None):
    """(dates (n,), price (n, 24), exogenous (n, 24, 2)) for complete days; hourly series reshaped by calendar day."""
    import pandas as pd
    path = os.path.join(data_dir or DATA_DIR, f"{market}.csv")
    df = pd.read_csv(path)
    df.columns = ["Date", "Price", "Exogenous 1", "Exogenous 2"][:len(df.columns)]
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").drop_duplicates("Date")
    day = df["Date"].dt.normalize()
    cnt = df.groupby(day)["Price"].transform("size")
    df, day = df[cnt == 24], day[cnt == 24]
    df = df.dropna()
    day = day.loc[df.index]
    cnt = df.groupby(day)["Price"].transform("size")
    df, day = df[cnt == 24], day[cnt == 24]
    dates = day.iloc[::24].values
    P = df["Price"].values.reshape(-1, 24)
    E = np.stack([df["Exogenous 1"].values.reshape(-1, 24), df["Exogenous 2"].values.reshape(-1, 24)], -1)
    return dates, P.astype(np.float64), E.astype(np.float64)


def _holiday_flags(market, dates):
    try:
        import holidays
        h = holidays.country_holidays(HOLIDAY_COUNTRY[market])
        return np.array([float(pd_ts.date() in h) for pd_ts in _to_ts(dates)])
    except Exception:
        return np.zeros(len(dates))


def _to_ts(dates):
    import pandas as pd
    return list(pd.to_datetime(dates))


def features(market, dates, E):
    """Unstandardized features (n, 29): exogenous 1 and 2 per two-hour block, day of week and week of year (sin / cos),
    holiday flag."""
    import pandas as pd
    ts = pd.to_datetime(dates)
    dow = ts.dayofweek.values
    woy = ts.isocalendar().week.values.astype(float)
    nd = len(dates)
    blk = E.reshape(nd, 12, 2, 2).mean(2)                  # (n, 12 blocks, 2 exogenous)
    return np.c_[blk[:, :, 0], blk[:, :, 1], _holiday_flags(market, dates),
                 np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7),
                 np.sin(2 * np.pi * woy / 52), np.cos(2 * np.pi * woy / 52)]


def epf_year_problem(name):
    """name = 'epfy_<MARKET>_L<L>': single split on the last three years (3 x 364 days) of the market. Training: the
    first two years; the third year is split by alternating weeks into validation (even weeks) and test (odd weeks),
    so both cover every season and neither is used for training. Strike and feature scaling from the training days."""
    from pyepo_benchmark import LeveragedPortfolioSolver
    market, _, L = name[len("epfy_"):].partition("_L")
    L = float(L or 10)
    key = (market, "year")
    if key not in _cache:
        dates, P, E = load_market(market)
        _cache[key] = (dates, P, features(market, dates, E))
    dates, P, X0 = _cache[key]
    nd = len(P)
    a0, a = nd - 3 * 364, nd - 364
    blocks = P.reshape(nd, 12, 2).mean(2)
    cost = np.quantile(P[a0:a].mean(1), 0.84)
    C = np.c_[blocks, P.mean(1) - cost]
    mu, sd = X0[a0:a].mean(0), X0[a0:a].std(0) + 1e-9
    X = (X0 - mu) / sd
    third = np.arange(a, nd)
    week = (third - a) // 7
    va, te = third[week % 2 == 0], third[week % 2 == 1]
    solve = LeveragedPortfolioSolver(12, 3, L)
    solve.aggregate = True
    solve.split = dict(train=(str(dates[a0])[:10], str(dates[a - 1])[:10]), third=(str(dates[a])[:10], str(dates[-1])[:10]))
    return (X[a0:a], C[a0:a], X[va], C[va], X[te], C[te]), solve
