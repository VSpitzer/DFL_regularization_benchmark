# S&P 500 prices

Daily adjusted closing prices, 1990-01-02 to 2022-12-28 (8313 trading days):

- `sp500_dataset.csv.gz`: 20 constituents of the S&P 500 (AAPL, AMD, BAC, BBY, CVX, GE, HD, JNJ, JPM, KO, LLY, MRK, MSFT,
  PEP, PFE, PG, RRC, UNH, WMT, XOM);
- `sp500_index.csv.gz`: the S&P 500 index.

Copied unchanged from the skfolio package (`skfolio/datasets/data/`, version 1.17.11, BSD 3-Clause License), where they
are loaded by `load_sp500_dataset()` and `load_sp500_index()`. skfolio describes them as a stale dataset for testing and
examples, not as authoritative market data. Used by the spx suite (`protocol/problems.py`, `spx_problem_data`).
