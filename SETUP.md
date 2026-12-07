# Setup Guide – Dealer Position Attribution Software

Four steps reproduce every figure and table of the report from public data. You need Python 3.11 or newer, Git and an internet connection; no accounts or API keys.

## 1. Clone the repo

```
git clone [GITHUB_REPO_URL_PLACEHOLDER]
cd onlab
```

## 2. Install

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 3. Run the scripts

Run these in order. The first command downloads the data and takes about 20–40 minutes; the rest take about a minute together.

```
python scripts/download_data.py
python scripts/build_data.py
python scripts/run_attribution.py
python scripts/run_validation.py
python scripts/run_indicators.py
python scripts/run_risk.py
python scripts/make_figures.py
```

## 4. Find the results

Figures are saved in `reports/figures/` and result tables in `data/results/`.

| In the report | File |
| --- | --- |
| Figure 1 | `reports/figures/fig1_cumulative_pnl.png` |
| Figure 2 | `reports/figures/fig3_waterfall_2022.png` |
| Figure 3 | `reports/figures/fig5_pnl_vs_risk_share.png` |
| Figure 4 | `reports/figures/fig6_model_vs_etf_21y.png` |
| Figure 5 | `reports/figures/fig7_var_backtest.png` |
| Figure 6 | `reports/figures/fig8_stress_scenarios.png` |
| Table 2 | `data/results/indicators_full_period.csv` |
| Table 3 | `data/results/var_backtest.csv` |

To check that everything works, run the automated tests: `python -m unittest discover tests`.
