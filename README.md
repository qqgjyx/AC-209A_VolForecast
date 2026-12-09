# [CS1090A / AC209A Fall 2026] Forecasting Stock Volatility on the S&P 500

**Can pooled machine learning beat per-stock HAR at forecasting next-week realized volatility?**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/qqgjyx/AC-209A_VolForecast/blob/main/ms4.ipynb)
[![CI](https://github.com/qqgjyx/AC-209A_VolForecast/actions/workflows/ci.yml/badge.svg)](https://github.com/qqgjyx/AC-209A_VolForecast/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org)

Course project 12 for Harvard CS1090A / AC209A, Fall 2026, Canvas group 38: Ashley Lee, Juntang Wang,
Shuo Yang, Simon Manivong and Terry Su. TF mentor: Daniel More Torres.

## 📌 Question

For each S&P 500 stock and week, forecast next week's log realized variance, measured by the
Garman-Klass range estimator from daily prices.

1. Out of sample (2019-2026), does a pooled model with cross-sectional features (ridge/lasso,
   gradient-boosted trees) beat per-stock HAR on QLIKE and MSE, under a Diebold-Mariano test at 5%?
2. Which feature blocks account for any gain, and does it hold in calm and in stress weeks?

The portfolio backtest of the original proposal is out of scope, per the staff notes.

## 📈 Result

On the test years 2019-2026 (205,913 stock-weeks in 410 weeks, read once after every choice was
frozen and tagged `ms4-frozen`), relative to per-stock HAR; lower QLIKE is better:

| Model | QLIKE | vs per-stock HAR | Holm p | in the 10% confidence set |
|---|---|---|---|---|
| Per-stock HAR | 0.201 | | | no |
| Pooled HAR + market | 0.184 | -8.3% | 0.49 | no |
| GARCH(1,1) | 0.250 | +24.4% | <0.001 | no |
| Trees | 0.169 | -15.9% | <0.001 | no |
| Ridge (primary) | 0.166 | -17.6% | <0.001 | no |
| Ridge + trees | 0.163 | -18.9% | <0.001 | yes |

The gain holds in every test year and in the 29 stress weeks (ridge 0.356 against 0.505).
Earnings timing is the feature block that matters most. Details: [`ms4.ipynb`](ms4.ipynb) and
[`deliverables/ms4/report.pdf`](deliverables/ms4/report.pdf).

## 📦 Installation

```bash
git clone https://github.com/qqgjyx/AC-209A_VolForecast.git
cd AC-209A_VolForecast
uv sync            # or: pip install -e ".[notebook]"
```

LightGBM needs the OpenMP runtime: `brew install libomp` if `import lightgbm` fails.

Keys are needed only to refetch the data (`BUCKET_ID=""`), in `.env` (git-ignored):
`ALPACA_API_KEY_ID` and `ALPACA_API_SECRET_KEY` from a free Alpaca paper-trading account,
`SEC_USER_AGENT="Your Name your@email"` for SEC EDGAR, and for CRSP a WRDS account (`WRDS_USERNAME`,
the password in `~/.pgpass`, `uv sync --extra crsp`; a plain `uv sync` removes that extra again).

## 🚀 Notebooks

- [`ms4.ipynb`](ms4.ipynb), Milestone 4 (final): the extensions judged on validation (leak fix
  for the earnings block, market-state features, tree grid, ridge with trees on its residuals),
  the frozen configuration, and the single run on the test years with Diebold-Mariano tests,
  Holm's correction, the model confidence set, calm and stress weeks, and a drop-one-block
  ablation. About 25 minutes; the ablation's forecasts come from the data pack unless
  `RECOMPUTE = True`.
- [`ms3.ipynb`](ms3.ipynb), Milestone 3: EDA of the training years with factor research (rank IC,
  factor evolution by year and regime, clustering, a multi-factor composite, factors evolved by
  genetic programming), the baselines (per-stock and pooled HAR, HAR with market volatility,
  GARCH), a first ridge and lasso on every feature, all scored on the validation years 2016-2018
  with QLIKE, MSE and Diebold-Mariano tests, and the modeling pipeline. The test years stay sealed.
- [`ms2.ipynb`](ms2.ipynb), Milestone 2: gets, understands and cleans the data, builds the
  stock-week modeling table and states the revised question.

Run any of them locally or on Colab with the badge above, or upload the `.ipynb` alone: **each
runs on its own**. On a first run it downloads the team bucket (Google Drive, private to the team and the
TF) with every cache it reads, CRSP included, and the `volforecast` package, so the numbers match
the committed outputs.

## 🗂️ Repository Structure

```
AC-209A_VolForecast/
├── ms2.ipynb               # Milestone 2: get, understand, clean, question (Colab-runnable)
├── ms3.ipynb               # Milestone 3: EDA, factors, baselines, validation results, pipeline
├── ms4.ipynb               # Milestone 4: extensions, frozen configuration, test years, blocks
├── src/volforecast/
│   ├── data.py             # fetch + cache: membership, Yahoo, Alpaca, FRED, SEC, CRSP; RENAMES, ...
│   ├── clean.py            # index spells, cleaning rules with a log, price adjustment, coverage
│   ├── features.py         # range estimators, weekly table and target, HAR, market (state), earnings
│   ├── alpha158.py         # qlib's Alpha158 without qlib, ported from FToken
│   ├── diagnostics.py      # variance shares and stress weeks by split (slides 8, 9, 14, 15)
│   ├── prior_findings.py   # six earlier findings rerun on the training years (Phase 4)
│   ├── pipeline.py         # load_tables from the caches; walk_forward refits with an embargo
│   ├── eda.py              # split summary, tails, variance decomposition, binned means
│   ├── factors.py          # rank IC, ICIR, clusters, composite, gplearn factor evolution
│   ├── models.py           # per-stock / pooled / fixed-effects HAR, GARCH, ridge-lasso pipeline, stack
│   ├── gbt.py              # pooled gradient-boosted trees (LightGBM), L2 or QLIKE loss
│   ├── metrics.py          # QLIKE, MSE, Diebold-Mariano, Holm, model confidence set, regime gap
│   └── plots.py            # the figures in images/
├── scripts/
│   ├── smoke_test.py       # every stage on synthetic data; --notebooks executes the notebooks
│   ├── findings.py         # writes findings.tex and two figures, checked against numbers.tex
│   ├── pack_data.py        # packs data/ and a volforecast wheel into the team bucket
│   ├── pack_submission.py  # the Milestone 4 code zip, from committed files only
│   └── build_rv5.py        # 5-minute realized variance for every member since 2016 (hours)
├── tests/                  # one test file per module, incl. no-lookahead tests
├── deliverables/ms2/       # slides and revised proposal (LaTeX + PDF)
├── deliverables/ms3/       # Milestone 3 slides (LaTeX + PDF); numbers.tex from ms3.ipynb
├── deliverables/ms4/       # final report (NeurIPS style), video slides and script; numbers.tex
├── data/README.md          # sources, licences, known gaps (the data itself is git-ignored)
├── images/                 # figures for the notebook, slides and proposal
└── out/                    # regenerable outputs, e.g. weekly.parquet (git-ignored)
```

## 📊 Data

| Source | What | Licence / terms |
|---|---|---|
| [fja05680/sp500](https://github.com/fja05680/sp500) | point-in-time S&P 500 membership since 1996 | see repo |
| [Yahoo Finance](https://pypi.org/project/yfinance/) via yfinance | daily OHLCV, 2005-2026 | no redistribution |
| [Alpaca](https://docs.alpaca.markets/docs/about-market-data-api) | daily and 5-minute bars from 2016, delisted symbols included | free account, no redistribution |
| [FRED](https://fred.stlouisfed.org/) | VIX, 3-month VIX, BAA-Treasury spread, 10y-2y slope, T-bill | public |
| [SEC EDGAR](https://www.sec.gov/search-filings/edgar-application-programming-interfaces) | earnings dates from 8-K Item 2.02, SIC codes | public domain |
| [CRSP](https://wrds-www.wharton.upenn.edu) via WRDS | every member's daily prices 2005-2025, for the survivorship check | team licence; in the private bucket only |

See [`data/README.md`](data/README.md) for pinned versions, cleaning decisions and known gaps.

## 🤖 Generative AI

Claude Code (Anthropic) was used to write code, tests and text in this repository. The group set
the question and the evaluation protocol, reviewed the work and verified the results.

## 🔁 Development

```bash
uv run pytest                                    # unit tests, incl. no-lookahead checks
uv run python scripts/smoke_test.py              # offline pipeline check
uv run python scripts/smoke_test.py --notebooks  # also executes the three notebooks in place
uv run ruff check . && uv run ruff format --check src tests scripts && uv run mypy
```

CI runs lint, types, the tests and the offline smoke test on every pull request; it does not
execute the notebook, which needs the network. Work on a branch and open a pull request into `main`.
