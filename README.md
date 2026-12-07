# Dealer P&L Attribution

BME project laboratory (BMEVITMM379), Mizser Ádám Zoltán. Supervisor: Ficzere Dániel.

**Goal:** estimate the weekly economic P&L of the aggregate primary-dealer fixed-income book, using
the NY Fed's published positions and observed market moves. The P&L is attributed across a product
hierarchy and across risk factors, and the method is validated on history.

## Decisions (October 2026)

| Topic | Decision |
|---|---|
| Language | Python (pandas, numpy, scipy). Processed tables are long-form CSV, so they port to kdb+/q if needed. |
| Asset classes, in build order | 1. Treasury bills, nominal coupons, FRNs. 2. TIPS. 3. Corporates (IG by maturity, HY). 4. Agency debt. 5. Agency MBS. |
| Excluded | Munis, ABS, non-agency MBS/CMBS, commercial paper: no usable free market data, or negligible positions. |
| History | Treasuries and TIPS: Apr 2013 to now. Corporates: Oct 2023 to now (maturity-bucket spreads on FRED cover only ~3 years). |
| Horizon | Weekly, Wednesday to Wednesday, matching the FR 2004 as-of dates. P&L is earned on start-of-week positions. |
| Yield curves | Fed staff Svensson curves (Gürkaynak–Sack–Wright): nominal (feds200628) and TIPS real (feds200805). |
| Exposure | Each bucket is mapped to representative bond(s), giving PV01, key-rate DV01s, convexity and (for credit) CS01. |
| Attribution | Risk-based P&L explain: carry and roll-down + Σ key-rate DV01 × Δyield + ½ convexity × Δy² + CS01 × Δspread + unexplained. Curve moves are also summarised as level/slope/curvature (PCA). |
| Validation | Risk-based vs full-revaluation P&L using the FRTB P&L attribution test metrics (Spearman correlation, Kolmogorov–Smirnov). Modelled bucket returns vs bond ETF and index returns. Implied net trading vs reported volumes. Stress episodes: 2013 taper tantrum, Mar 2020, 2022, Mar 2023, Apr 2025. |

## Layout

```
scripts/download_data.py      fetch all raw data into data/raw/
scripts/build_data.py         build the cleaned data model in data/processed/
scripts/run_attribution.py    weekly P&L attribution -> data/results/
scripts/run_validation.py     FRTB P&L attribution test and ETF comparison -> data/results/
scripts/run_indicators.py     performance indicators by hierarchy level and year -> data/results/
scripts/run_risk.py           VaR/ES forecasts, backtests and stress scenarios -> data/results/
scripts/make_figures.py       report figures -> reports/figures/
data/raw/                     untouched downloads (git-ignored)
data/reference/hierarchy.csv  product hierarchy: FR 2004 series -> asset class / sub-class / bucket
data/processed/               cleaned, unified data model (git-ignored, rebuilt by build_data.py)
data/results/                 model outputs (git-ignored, rebuilt by the run scripts)
src/pdattrib/                 package: loaders, curves, pricing, attribution (Treasuries), corporates,
                              validation, indicators, risk_forecast, stress
tests/                        unit and data-quality tests
docs/methodology.md           methodology outline
reports/figures/              report figures (PNG, git-ignored, rebuilt by make_figures.py)
```

## Processed data model

| Table | Content |
|---|---|
| positions | Weekly net market value (USD mn) per FR 2004 bucket, with hierarchy columns |
| reconciliation | Each reported total vs the sum of its buckets, per week |
| coverage | Share of gross positions covered by in-scope asset classes |
| curve_nominal, curve_real | Daily Svensson parameters (Fed GSW) plus bill zero rates and the TIPS 20-30y slope |
| market_weekly | The curve snapshot used for each Wednesday (as-of join) |
| spreads | Daily credit spreads, corporate yields, mortgage and funding rates (decimals) |
| etf_weekly | Wednesday-to-Wednesday ETF total returns (validation) |

## Setup

See [SETUP.md](SETUP.md) for the step-by-step guide. In short:

```
git clone [GITHUB_REPO_URL_PLACEHOLDER]
cd onlab
python -m venv .venv
.venv\Scripts\activate          (Windows)
pip install -r requirements.txt
python scripts/download_data.py          (first time; later runs fetch only missing series)
python scripts/build_data.py
python scripts/run_attribution.py
python scripts/run_validation.py
python scripts/run_indicators.py
python scripts/run_risk.py
python scripts/make_figures.py
python -m unittest discover tests        (or: pytest)
```

The first download takes a while: about 2,000 NY Fed series are fetched one at a time. Any failed
series are listed at the end and in `data/raw/download_log.json`. To pick up new weeks later, run
`python scripts/download_data.py --refresh`.

## Model outputs

| File | Content |
|---|---|
| pnl_bucket_weekly.csv | One row per week x bucket: carry, roll-down, inflation, financing, key-rate terms, convexity, residual, total (USD mn) |
| risk_bucket_weekly.csv | Start-of-week market value, DV01, key-rate DV01s and convexity per bucket |
| pnl_subclass_yearly.csv | P&L components summed by year and sub-class |
| validation_pla.csv | FRTB P&L attribution test per book / sub-class / bucket |
| validation_etf.csv | Modelled bucket returns vs bond ETF returns |
| indicators_full_period.csv | Performance indicators per node (book, sub-class, bucket, harmonised bucket), Apr 2013 - now |
| indicators_yearly.csv | The same indicators per calendar year (book and sub-class) |
| curve_moves_weekly.csv | Weekly zero-rate changes at the key tenors (bp), nominal and real |
| var_forecasts_weekly.csv | Weekly VaR (99%, 97.5%) and ES (97.5%) forecasts of the Treasury book, three methods, with realised P&L |
| var_backtest.csv | Kupiec, Christoffersen, Basel traffic-light and Acerbi-Szekely Z2 results per method |
| stress_scenarios.csv | Full-revaluation and first-order P&L of the latest book per scenario and bucket |

Status (Dec 2026): Treasury bills, coupons, FRNs and TIPS (Apr 2013 - Oct 2026) and corporate bonds
(IG and HY, Oct 2023 - Oct 2026) are implemented, with performance indicators, VaR/ES forecasts and
backtests, stress scenarios and nine report figures. Agency debt and agency MBS are left as future work.

## Data licensing note

ICE BofA series from FRED are for internal use only. Raw ICE values are therefore not republished in
reports; only derived results are shown.
