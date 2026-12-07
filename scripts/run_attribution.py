"""Run the weekly P&L attribution and write results to data/results/. From the project root:

    python scripts/run_attribution.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from pdattrib.attribution import aggregate, run_treasury  # noqa: E402
from pdattrib.corporates import run_corporates  # noqa: E402
from pdattrib.paths import DATA, PROCESSED, RAW  # noqa: E402

RESULTS = DATA / "results"


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    pos = pd.read_csv(PROCESSED / "positions.csv", parse_dates=["asof"])
    mkt = pd.read_csv(PROCESSED / "market_weekly.csv", parse_dates=["asof"])
    spr = pd.read_csv(PROCESSED / "spreads.csv", parse_dates=["date"])
    fred = pd.read_csv(RAW / "fred" / "fred_long.csv", parse_dates=["date"])
    cpi = fred[fred["series"] == "CPIAUCNS"].set_index("date")["value"].dropna()

    pnl_t, risk_t = run_treasury(pos, mkt, spr, cpi)
    pnl_c, risk_c = run_corporates(pos, mkt, spr)
    pnl = pd.concat([pnl_t, pnl_c], ignore_index=True)
    risk = pd.concat([risk_t, risk_c], ignore_index=True)
    kr = [c for c in pnl if c.startswith(("kr_", "rkr_"))]
    pnl[kr + ["spread"]] = pnl[kr + ["spread"]].fillna(0.0)
    risk["cs01"] = risk["cs01"].fillna(0.0)
    pnl.to_csv(RESULTS / "pnl_bucket_weekly.csv", index=False)
    risk.to_csv(RESULTS / "risk_bucket_weekly.csv", index=False)
    aggregate(pnl, ["asset_class", "sub_class"], freq="YE").to_csv(
        RESULTS / "pnl_subclass_yearly.csv", index=False)

    yearly = aggregate(pnl, ["asset_class"], freq="YE")
    pd.set_option("display.width", 200)
    for ac, g in yearly.groupby("asset_class"):
        print(f"\n{ac}: modelled economic P&L by year (USD mn)")
        print(g.drop(columns="asset_class").set_index("period").round(0).to_string())
    print(f"\n{len(pnl):,} bucket-weeks written to {RESULTS}")


if __name__ == "__main__":
    main()
