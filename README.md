# Stabilizing decision-focused learning: cost clipping and the gradient fix

Code for the experiments on SPO+, DPO and DBB with cost clipping ($r^c$, $\kappa$) and the gradient fix
(unit-length decision differences for SPO+ and DBB; control variate plus unit length for DPO), treated as
hyperparameters of the training.

Problems kept in the repository:

| Problem | Where | Name |
|---|---|---|
| X-vertex problems (3-vertex and 12-vertex, instances c1–c3) | `three_vertex/` | `run_three_vertex.py` |
| Shortest path on a 5 × 5 grid, PyEPO generator of degree $q$ | `benchmarks/pyepo_benchmark.py` | `sp` |
| Knapsack with 32 items, PyEPO generator of degree $q$ | `benchmarks/pyepo_benchmark.py` | `knapsack` |
| Leveraged portfolio on real day-ahead electricity prices (BE, DE, FR, NP, PJM) | `benchmarks/epf.py` | `epfy_<MARKET>_L<L>` |

The three-vertex code is adapted from the benchmark of Jayanta Mandi
(https://github.com/PredOpt/predopt-benchmarks); the benchmark data follow the PyEPO generator
(Tang & Khalil, 2024); the electricity prices are the open-access benchmark of Lago et al. (2021, Applied Energy
293:116983), Zenodo record 4624805 (CC BY 4.0).

## Installation

```bash
conda create -n dfl_reg python=3.11 -y
conda activate dfl_reg
pip install torch --index-url https://download.pytorch.org/whl/cpu    # CPU build of torch (no CUDA download)
pip install -r requirements.txt
```

Python 3.10 or newer. The protocol runs on the CPU only. `requirements-legacy.txt` holds the 2022 versions needed
only by the article's original Lightning scripts for the X-vertex problems (`three_vertex/run_three_vertex.py`),
which the protocol does not use.

## Layout

```
pilot.sh, run_all.sh, stop_all.sh   short pilot / unattended full run / stop (Linux, macOS; launch.py elsewhere)
pilot_epfy.sh, run_epfy.sh      the same for the epfy suite (earlier EPF portfolio, 5 markets)
pilot_epfyn.sh, run_epfyn.sh    the same for the epfyn suite (epfy with 6 and 24 items)
pilot_spx.sh, run_spx.sh        the same for the spx suite (the portfolio on S&P 500 data)
pilot_ff12.sh, run_ff12.sh      the same for the ff12 suite (the portfolio on the Fama-French 12 industries)
pilot_ff12v.sh, run_ff12v.sh    the same for the ff12v suite (the same data, weekly realized volatilities)
pilot_epfyk.sh, run_epfyk.sh    the same for the epfyk suite (epfy, clipping with a searched radius)
pilot_epfykw.sh, run_epfykw.sh  the same for the epfykw suite (the radius searched over [0.001, 10])
launch.py                       supervisor: N single-threaded workers, restarted if they crash
run_protocol.py                 worker: TPE studies, fresh-seed re-training with diagnostics, sensitivity, baselines
protocol/
  arms.py                       arms, search space, tuning constants, cells, studies
  seeds.py                      seed ranges (selection 0-9, fresh 100-109, sensitivity 200-204)
  cells.py                      electricity market of the portfolio cells
  problems.py                   the 15 cells as data blocks + exact solvers (X-vertex, sp, knapsack, electricity)
  trainer.py                    one training run: SPO+ / DPO / DBB with every option, diagnostics, baselines
  freeze.py                     frozen_protocol.json (+ frozen_epfy.json) + sha256 (the runner refuses to start if
                                the code changed)
  analyze.py                    the analysis of protocol section 5, from the exported results
  test_protocol.py              checks against the protocol document (run before every launch)
  estimate.py, status.py        time and output-size estimate from the pilot, progress of a run
  export.py                     packs a run into results/<run>_results.jsonl.gz (the file to copy back)
three_vertex/                   X-vertex problems
  run_three_vertex.py           training of one configuration (run_one), records rho_eta
  rho_eta.py                    exact stability radius and stability ratio rho_eta
  Trainer/                      models (PO_models_rebuttal.py: every method x option), regularizations,
                                problem and data loading
  DPO/                          perturbed optimizers (DPO)
  data/                         the instances (rotation angles and true costs)
benchmarks/
  pyepo_benchmark.py            data generators, exact solvers, training of SPO+ / DPO / DBB (make_problem, train)
  regularizers.py               clipping and the other regularizations
  epf.py                        electricity-price portfolio (data loading, features, split)
Electricity_prices/             BE.csv, DE.csv, FR.csv, NP.csv, PJM.csv (Lago et al., 2021)
SP500_prices/                   20 S&P 500 stocks and the index, daily, 1990-2022 (from skfolio; see its README)
FF_industry_returns/            Fama-French 12 industries and factors, daily (downloaded; see its README)
theory/                         notes on the theory
```

## Running the protocol

```bash
pip install -r requirements.txt
./pilot.sh               # ~ minutes: every arm on one cell per family, then the time estimate
./run_all.sh             # the full protocol in the background (closing the terminal does not stop it)
python -m protocol.status
./stop_all.sh            # stop; ./run_all.sh resumes where it stopped
```

On Windows (or without bash): `python launch.py --pilot`, then `python launch.py` (start it with `start /b`, or
inside a session that stays open). CPU use is capped at 16 cores: 16 single-threaded workers by default (fewer
if the machine has fewer cores; `--workers` / the scripts' first argument can lower it, never raise it above 16),
and on Linux the processes are pinned to 16 cores.

**The file to copy back** is `results/protocol_results.jsonl.gz` (about 20 MB for the whole protocol), written
when the workers finish; `python -m protocol.export` rewrites it at any time from what has run so far (check its
manifest line for completeness). It holds everything the analysis needs: one record per TPE trial (parameters,
per-seed validation regrets, halving outcome, seconds, solver calls), one per fresh-seed run (validation and test
regret, diagnostics), the sensitivity curves, the baselines, and the frozen protocol; `protocol.export.load()` reads
it. The working files in `results/protocol/` (`db/`: one Optuna sqlite file per study, up to ~1.5 GB; `logs/`;
`claims/`, `done/`: the queue) are only needed to resume a run and can be deleted afterwards. Keep `results/` (or at
least `--db-dir`) on a local disk, not on a synced folder such as OneDrive. After a change of the protocol code, `python -m protocol.freeze`
re-freezes it (commit `protocol/frozen_protocol.json` before the first run).

### The epfy suite (earlier EPF portfolio, 5 markets)

The same arms, tuning and seeds as the electricity cells of the protocol, run on the EPF portfolio as first designed
(`benchmarks/epf.py`, `epf_year_problem`: 12 two-hour blocks plus a peaking-unit lot on price levels, day-ahead
forecast features, last three years with alternating-week validation / test), for BE, DE, FR, NP and PJM at
L = 1, 10, 100: 15 cells, 945 TPE studies (C2 not run). It is a separate suite with its own frozen config
(`protocol/frozen_epfy.json`) and results folder, and leaves the main protocol and its results untouched.

```bash
./pilot_epfy.sh          # pilot + time estimate (Windows: python launch.py --suite epfy --pilot)
./run_epfy.sh            # the suite, unattended (Windows: python launch.py --suite epfy)
python -m protocol.status --suite epfy
python -m protocol.analyze results/protocol_epfy_results.jsonl.gz --out results/analysis_epfy
```

The file to copy back is `results/protocol_epfy_results.jsonl.gz`.

### The epfyw suite (regret-weighted fix for DBB)

One extra arm, A2w: DBB with each decision difference set to unit length and weighted by its true regret,
d_i / ||d_i|| * |c_i . d_i| / ||c_i|| (A2 sets every difference to unit length). It runs on the 10 epfy cells at
L = 10 and 100 (30 studies, own frozen config `protocol/frozen_epfyw.json`), and is compared, paired by study and
seed, with the epfy suite's A0, A2, A1 and R runs:

```bash
python run_protocol.py --suite epfyw --worker 0      # one process per worker (or: python launch.py --suite epfyw)
python -m protocol.export --suite epfyw
python -m protocol.analyze_w results/protocol_epfy_results.jsonl.gz results/protocol_epfyw_results.jsonl.gz --out results/analysis_epfyw
```

### The epfm suite (several futures lots, DBB)

The epfy portfolio with three futures lots instead of one (`protocol/problems.py`, `EPFM_FUTURES`): the baseload lot
of epfy (strike at the 84th percentile of the training days, leverage L), and a peak-hours (08:00-20:00) and an
off-peak lot, each with the strike at the 97th percentile and leverage 3 L, profitable on 0.3-2.5% of the training
days: costly, rarely right decisions, like the far vertex of X-vertex. A lot is one distinct block or one futures lot
(500 feasible decisions, exact solver). DBB only, arms A0, A2 and A2w at 64 trials, 5 markets x L = 10, 100
(90 studies, `protocol/frozen_epfm.json`):

```bash
python run_protocol.py --suite epfm --worker 0       # one process per worker (or: python launch.py --suite epfm)
python -m protocol.export --suite epfm
python -m protocol.analyze_w results/protocol_epfm_results.jsonl.gz --out results/analysis_epfm
```

### The epfyn suite (epfy with 6 and 24 items)

The epfy portfolio with 6 (four-hour blocks) and 24 (hourly) items in place of the 12 two-hour blocks
(`protocol/problems.py`, `epfy_items_data`; with 12 items it reproduces epfy exactly). Everything else is epfy's:
markets, L = 1, 10, 100, K = 3 lots, peaking lot and strike, split, features (the 12-block day-ahead forecasts, so
that only the decision problem changes), all arms, tuning and seeds. 30 cells, 1890 studies, own frozen config
`protocol/frozen_epfyn.json`; about twice the compute of the epfy suite.

```bash
./pilot_epfyn.sh         # pilot + time estimate (Windows: python launch.py --suite epfyn --pilot)
./run_epfyn.sh           # the suite, unattended (Windows: python launch.py --suite epfyn)
python -m protocol.status --suite epfyn
python -m protocol.analyze results/protocol_epfyn_results.jsonl.gz --out results/analysis_epfyn
```

The file to copy back is `results/protocol_epfyn_results.jsonl.gz`.

### The spx suite (the portfolio on S&P 500 data)

The same leveraged portfolio on stock data (`protocol/problems.py`, `spx_problem_data`; data in `SP500_prices/`,
copied from the skfolio package). Items: 12 S&P 500 stocks (AAPL, MSFT, JPM, BAC, XOM, CVX, JNJ, UNH, PG, KO, HD,
WMT); costs: next-day returns in %; leveraged lot: an S&P 500 index future paying L x (index return - strike), strike
at the 84th percentile of the training days' index returns; K = 3 lots, L = 1, 10, 100. Features at the close of
day t (56): for each stock and the index, the 1-, 5- and 20-day returns and the 20-day volatility, plus day of week
and of year. Train on 2010-2019; 2020-2022 split by alternating weeks into validation and test. All arms, tuning and
seeds as epfy (189 studies, `protocol/frozen_spx.json`).

```bash
./pilot_spx.sh           # pilot + time estimate (Windows: python launch.py --suite spx --pilot)
./run_spx.sh             # the suite, unattended (Windows: python launch.py --suite spx)
python -m protocol.analyze results/protocol_spx_results.jsonl.gz --out results/analysis_spx
```

The file to copy back is `results/protocol_spx_results.jsonl.gz`.

### The ff12 suite (the portfolio on the Fama-French 12 industries)

The same leveraged portfolio on the Fama-French 12 industry portfolios (daily, value-weighted; `protocol/problems.py`,
`ff12_problem_data`), free of survivorship bias. Items: the 12 industries; costs: next-day returns in %; leveraged lot:
a market future paying L x (Mkt-RF - strike), strike at the 84th percentile of the training days' Mkt-RF; K = 3 lots,
L = 1, 10, 100. Features at the close of day t (56): for each industry and the market, the 1-, 5- and 20-day returns
and the 20-day volatility, plus day of week and of year. Train on 2010-2019; 2020-2025 split by alternating weeks into
validation and test. All arms, tuning and seeds as epfy (189 studies, `protocol/frozen_ff12.json`). The two data files
are downloaded, not committed: see `FF_industry_returns/README.md`; the run checks their SHA-256 against the frozen
config.

```bash
./pilot_ff12.sh          # pilot + time estimate (Windows: python launch.py --suite ff12 --pilot)
./run_ff12.sh            # the suite, unattended (Windows: python launch.py --suite ff12)
python -m protocol.analyze results/protocol_ff12_results.jsonl.gz --out results/analysis_ff12
```

The file to copy back is `results/protocol_ff12_results.jsonl.gz`.

### The ff12v suite (the same data, weekly realized volatilities: epfy-like)

An epfy-like version on the same two files (`protocol/problems.py`, `ff12v_problem_data`): positive, spiky costs with
informative features, as epfy's price levels and day-ahead forecasts. Weekly decisions; item cost: next week's
realized volatility of each industry (annualised %, from its daily returns); leveraged lot: a market variance swap
paying L x (market realized volatility - strike), strike at the 84th percentile of the training weeks; K = 3 lots,
L = 1, 10, 100. Features at the end of week t (41): the realized volatility of the last 1, 4 and 13 weeks of each
industry and the market, plus the week of the year. Train on 2000-2019 (1042 weeks); 2020-2025 split by alternating
weeks into validation and test (157 / 156 weeks). All arms, tuning and seeds as epfy (189 studies,
`protocol/frozen_ff12v.json`, which records the data files' SHA-256).

```bash
./pilot_ff12v.sh         # pilot + time estimate (Windows: python launch.py --suite ff12v --pilot)
./run_ff12v.sh           # the suite, unattended (Windows: python launch.py --suite ff12v)
python -m protocol.analyze results/protocol_ff12v_results.jsonl.gz --out results/analysis_ff12v
```

The file to copy back is `results/protocol_ff12v_results.jsonl.gz`.

### The epfyk suite (epfy, clipping with a searched radius)

Clipping r^c caps the predicted cost vector at the radius kappa = 1 (A1, A3, R), far below the cost norms of the
price-scale problems (hundreds on epfy), so there it is always on. The epfyk suite searches the radius relative to
the cost scale: kappa = k x mean training cost norm (after target normalization), k log-uniform in [0.1, 10], from
strong clipping to none. Arms A1k (clipping), A3k (clipping + fix) and Rk (R with the radius searched), all three
methods, the 15 epfy cells (405 studies, `protocol/frozen_epfyk.json`), compared, paired by study and seed, with the
epfy suite's A0, A1, A3 and R:

```bash
./pilot_epfyk.sh         # pilot + time estimate (Windows: python launch.py --suite epfyk --pilot)
./run_epfyk.sh           # the suite, unattended (Windows: python launch.py --suite epfyk)
python -m protocol.analyze_w results/protocol_epfy_results.jsonl.gz results/protocol_epfyk_results.jsonl.gz --out results/analysis_epfyk
```

The file to copy back is `results/protocol_epfyk_results.jsonl.gz`.

### The epfykw suite (the radius searched over a wider range)

The same three arms with k log-uniform in [0.001, 10] instead of [0.1, 10] (A1kw, A3kw, Rkw; 405 studies,
`protocol/frozen_epfykw.json`): epfyk's selected k piled up at its lower bound, and kappa = 1 (k ~ 0.007-0.010 on
epfy) lay outside its range. Compared with the epfy runs (A0, A1, A3, R) and the epfyk runs (A1k, A3k, Rk):

```bash
./pilot_epfykw.sh        # pilot + time estimate (Windows: python launch.py --suite epfykw --pilot)
./run_epfykw.sh          # the suite, unattended (Windows: python launch.py --suite epfykw)
python -m protocol.analyze_w results/protocol_epfy_results.jsonl.gz results/protocol_epfyk_results.jsonl.gz results/protocol_epfykw_results.jsonl.gz --out results/analysis_epfykw
```

The file to copy back is `results/protocol_epfykw_results.jsonl.gz`.

Implementation choices where the protocol text leaves room are listed at the top of `protocol/arms.py`
(C1 and C2 details, C3, the compute-matched DPO arm, the 128-trial continuation) and `protocol/problems.py`
(electricity portfolio).

## Problems

* **Shortest path and knapsack**: 1000 training, 250 validation and 1000 test samples, costs from 5 Gaussian
  features by PyEPO's polynomial generator of degree $q$, exact dynamic-programming solvers. Linear model, Adam,
  30 epochs, batches of 32.
* **X-vertex**: instances 1, 2, 3 of `Trainer/instability_problem.py` place the far vertex at $b = 1, 10, 100$
  (categories c1, c2, c3); 100 training, validation and test samples; MLP (10 hidden units), Adam, 30 epochs,
  scheduler.
* **Electricity portfolio of the protocol** (`elec:L<L>`, `protocol/problems.py`): one sample = one day of the
  market `protocol/cells.ELEC_MARKET`; assets: the 12 two-hour blocks, underlying: the daily mean price; returns are
  price changes scaled by the training price level; the futures lot pays $L$ times the underlying's excess return
  (financing cost at the 84th percentile of the training returns); features: lagged block prices and calendar
  terms; three chronological rolling-origin blocks (2 years train, 6 months validation, 6 months test).
* **Earlier electricity-price portfolio** (`epfy_<MARKET>_L<L>`, `benchmarks/epf.py`): one sample = one day; three
  lots, each one of the 12 two-hour delivery blocks or a lot of a peaking unit of capacity $L$; features:
  day-ahead exogenous forecasts per block, calendar terms; last three years, alternating-week validation / test.

## Options

* **Clipping** $r^c(\theta) = \min(1, \kappa/\|\theta\|)\,\theta$ of the estimate fed to the perturbation ($\kappa = 1$).
* **Gradient fix**: SPO+ and DBB use unit-length decision differences; DPO uses a control variate (subtract
  $y(\theta)$) plus division by the difference length.
* **Target normalization** (an ordinary hyperparameter): training on $\bar\theta\,\overline{\|\bar\theta\|}/\|\bar\theta\|$,
  the regret being computed with the original costs.

Training is seeded and deterministic: on CPU, a rerun reproduces the validation and test regrets up to the last
digits of floating-point reductions.
