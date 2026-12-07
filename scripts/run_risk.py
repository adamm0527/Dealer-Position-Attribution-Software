"""Risk forecasts, backtests and stress scenarios (run after run_attribution.py and
run_indicators.py). From the project root:

    python scripts/run_risk.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from pdattrib.paths import DATA, PROCESSED  # noqa: E402
from pdattrib.risk_forecast import backtest, forecast, weekly_exposures  # noqa: E402
from pdattrib.stress import run_stress  # noqa: E402

RESULTS = DATA / "results"


def main():
    pnl = pd.read_csv(RESULTS / "pnl_bucket_weekly.csv", parse_dates=["asof", "asof_end"])
    risk = pd.read_csv(RESULTS / "risk_bucket_weekly.csv", parse_dates=["asof"])
    moves = pd.read_csv(RESULTS / "curve_moves_weekly.csv", parse_dates=["asof", "asof_end"])

    fc = forecast(weekly_exposures(pnl, risk), moves)
    bt = backtest(fc)
    fc.to_csv(RESULTS / "var_forecasts_weekly.csv", index=False)
    bt.to_csv(RESULTS / "var_backtest.csv", index=False)

    pos = pd.read_csv(PROCESSED / "positions.csv", parse_dates=["asof"])
    mkt = pd.read_csv(PROCESSED / "market_weekly.csv", parse_dates=["asof"])
    cn = pd.read_csv(PROCESSED / "curve_nominal.csv", parse_dates=["date"])
    cr = pd.read_csv(PROCESSED / "curve_real.csv", parse_dates=["date"])
    spr = pd.read_csv(PROCESSED / "spreads.csv", parse_dates=["date"])
    st = run_stress(pos, mkt, cn, cr, spr)
    st.to_csv(RESULTS / "stress_scenarios.csv", index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print(f"VaR/ES backtest, Treasury book, {fc['asof'].min():%Y-%m-%d} .. "
          f"{fc['asof'].max():%Y-%m-%d} ({len(fc)} weeks):")
    cols = ["method", "level", "exceptions", "expected", "kupiec_p", "christoffersen_p",
            "weeks_green", "weeks_amber", "weeks_red", "es_z2"]
    print(bt[cols].round(3).fillna("").to_string(index=False))
    print(f"\nStress scenarios on the book of {st['asof'].iloc[0]:%Y-%m-%d} (USD bn):")
    t = st.pivot_table(index=["type", "scenario"], columns="asset_class", values="pnl_full",
                       aggfunc="sum", sort=False) / 1000
    t["total"] = t.sum(axis=1)
    t["first_order_total"] = st.groupby(["type", "scenario"], sort=False)[
        "pnl_first_order"].sum() / 1000
    print(t.round(2).to_string())


if __name__ == "__main__":
    main()
