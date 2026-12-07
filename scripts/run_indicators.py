"""Performance indicators by hierarchy level and period (run after run_attribution.py).

    python scripts/run_indicators.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from pdattrib.attribution import key_rate_moves  # noqa: E402
from pdattrib.indicators import indicator_table  # noqa: E402
from pdattrib.paths import DATA, PROCESSED  # noqa: E402

RESULTS = DATA / "results"
SHOW = ["weeks", "pnl_per_year", "return_on_gross_pct", "vol_ann", "sharpe", "max_drawdown",
        "hit_ratio", "pnl_per_dv01_bp", "carry_breakeven_bp_wk", "pnl_share", "risk_share",
        "timing_total", "timing_tstat"]


def main():
    pnl = pd.read_csv(RESULTS / "pnl_bucket_weekly.csv", parse_dates=["asof", "asof_end"])
    risk = pd.read_csv(RESULTS / "risk_bucket_weekly.csv", parse_dates=["asof"])
    mkt = pd.read_csv(PROCESSED / "market_weekly.csv", parse_dates=["asof"])
    moves = key_rate_moves(mkt)
    moves.to_csv(RESULTS / "curve_moves_weekly.csv", index=False)

    full_parts, year_parts = [], []
    for ac, sub in pnl.groupby("asset_class"):
        tag = {"asset_class": ac}
        full_parts += [
            indicator_table(sub, risk, moves, []).assign(level="book", **tag),
            indicator_table(sub, risk, moves, ["sub_class"]).assign(level="sub_class", **tag),
            indicator_table(sub, risk, moves, ["sub_class", "bucket"]).assign(
                level="bucket", **tag),
            indicator_table(sub, risk, moves, ["sub_class", "bucket_harmonised"]).assign(
                level="bucket_harmonised", **tag)]
        year_parts += [
            indicator_table(sub, risk, moves, [], by_year=True).assign(level="book", **tag),
            indicator_table(sub, risk, moves, ["sub_class"], by_year=True).assign(
                level="sub_class", **tag)]
    full = pd.concat(full_parts, ignore_index=True)
    yearly = pd.concat(year_parts, ignore_index=True)
    full.to_csv(RESULTS / "indicators_full_period.csv", index=False)
    yearly.to_csv(RESULTS / "indicators_yearly.csv", index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print("Full period, by hierarchy level:")
    print(full[["asset_class", "level", "sub_class", "bucket"] + SHOW].round(3).fillna("").to_string(index=False))
    print("\nBook level by year:")
    b = yearly[yearly["level"] == "book"]
    print(b[["asset_class", "period"] + SHOW].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
