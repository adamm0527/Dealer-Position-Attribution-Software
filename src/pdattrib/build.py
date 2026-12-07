"""Build the cleaned, unified data model in data/processed/.

    python -m pdattrib.build          (from the project root, with src on the path)

Outputs (all long/tidy CSV, dates are the Wednesday position dates unless noted)
    positions.csv        asof, keyid, hierarchy columns, mv_musd (net market value, USD mn)
    reconciliation.csv   asof, total_keyid, reported, sum_of_buckets, diff
    coverage.csv         asof, gross position in scope vs total (share of book modelled)
    curve_nominal.csv    daily: Svensson parameters + bill zero rates (cc decimals)
    curve_real.csv       daily: TIPS Svensson parameters + 20y->30y real slope
    market_weekly.csv    the market snapshot used for each Wednesday (as-of join)
    spreads.csv          daily credit spreads and yields (decimals)
    etf_weekly.csv       Wednesday-to-Wednesday ETF total returns
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import loaders
from .curves import PARAMS, bill_bey_to_cc
from .paths import PROCESSED

START = "2013-04-01"
BILL_TENORS = {"DGS1MO": 1 / 12, "DGS3MO": 0.25, "DGS6MO": 0.5}
SPREAD_SERIES = ["BAMLC0A0CM", "BAMLC1A0C13Y", "BAMLC2A0C35Y", "BAMLC3A0C57Y",
                 "BAMLC4A0C710Y", "BAMLC7A0C1015Y", "BAMLC8A0C15PY", "BAMLH0A0HYM2",
                 "BAMLC0A0CMEY", "BAMLH0A0HYM2EY", "DAAA", "DBAA",
                 "MORTGAGE30US", "MORTGAGE15US", "SOFR", "DFF"]


# --------------------------------------------------------------------------- positions
def build_positions(pd_long: pd.DataFrame, hierarchy: pd.DataFrame) -> pd.DataFrame:
    leaves = hierarchy[hierarchy["role"] == "leaf"]
    pos = pd_long.merge(leaves, on="keyid", how="inner")
    pos = pos[pos["asof"] >= START].rename(columns={"value": "mv_musd"})
    cols = ["asof", "keyid", "asset_class", "sub_class", "bucket", "bucket_harmonised",
            "mat_lo_y", "mat_hi_y", "in_scope", "mv_musd"]
    return pos[cols].sort_values(["asof", "keyid"]).reset_index(drop=True)


def build_reconciliation(pd_long: pd.DataFrame, positions: pd.DataFrame,
                         hierarchy: pd.DataFrame) -> pd.DataFrame:
    """Compare each reported total with the sum of its buckets.

    Each bucket is rounded to USD 1mn, so differences of a few million are rounding.
    Large differences mean a bucket is missing (e.g. a retired code not downloaded)."""
    leaf_total = hierarchy.set_index("keyid")["total_keyid"]
    p = positions.assign(total_keyid=positions["keyid"].map(leaf_total))
    sums = p.groupby(["asof", "total_keyid"])["mv_musd"].agg(["sum", "count"])
    totals = hierarchy.loc[hierarchy["role"] == "total", "keyid"]
    rep = pd_long[pd_long["keyid"].isin(totals) & (pd_long["asof"] >= START)]
    rep = rep.rename(columns={"keyid": "total_keyid", "value": "reported"})
    rec = rep.merge(sums.reset_index(), on=["asof", "total_keyid"], how="left")
    rec = rec.rename(columns={"sum": "sum_of_buckets", "count": "n_buckets"})
    rec["diff"] = rec["reported"] - rec["sum_of_buckets"]
    return rec.sort_values(["total_keyid", "asof"]).reset_index(drop=True)


def build_coverage(positions: pd.DataFrame) -> pd.DataFrame:
    g = positions.assign(gross=positions["mv_musd"].abs())
    cov = g.pivot_table(index="asof", columns="in_scope", values="gross", aggfunc="sum")
    cov = cov.rename(columns={True: "gross_in_scope", False: "gross_out_of_scope"}).fillna(0)
    cov["share_in_scope"] = cov["gross_in_scope"] / cov.sum(axis=1)
    return cov.reset_index()


# --------------------------------------------------------------------------- market data
def build_curve_nominal(gsw: pd.DataFrame, fred: pd.DataFrame) -> pd.DataFrame:
    c = gsw[PARAMS].dropna(subset=["BETA0", "BETA1", "BETA2", "TAU1"])
    c = c.loc[START:]
    bills = fred[list(BILL_TENORS)].reindex(c.index)
    for sid, m in BILL_TENORS.items():
        c[f"z_{sid[3:].lower()}"] = [bill_bey_to_cc(y, m) if np.isfinite(y) else np.nan
                                     for y in bills[sid]]
    return c.reset_index()


def build_curve_real(gsw_tips: pd.DataFrame, fred: pd.DataFrame) -> pd.DataFrame:
    c = gsw_tips[PARAMS].dropna(subset=["BETA0", "BETA1", "BETA2", "TAU1"]).loc[START:]
    slope = (fred["DFII30"] - fred["DFII20"]) / 100.0 / 10.0  # decimal per year
    c["slope_20_30"] = slope.reindex(c.index).ffill(limit=5)
    return c.reset_index()


def build_spreads(fred: pd.DataFrame) -> pd.DataFrame:
    s = fred[[c for c in SPREAD_SERIES if c in fred]].loc[START:] / 100.0
    return (s.reset_index().melt(id_vars="date", var_name="series", value_name="value")
            .dropna())


def wednesdays(positions: pd.DataFrame) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(sorted(positions["asof"].unique()), name="asof")


def asof_snapshot(daily: pd.DataFrame, dates: pd.DatetimeIndex, max_lag_days: int = 7):
    """Latest daily row on or before each date (the as-of join, like q's aj)."""
    left = pd.DataFrame({"asof": dates})
    right = daily.rename(columns={"date": "mkt_date"}).sort_values("mkt_date")
    out = pd.merge_asof(left, right, left_on="asof", right_on="mkt_date",
                        tolerance=pd.Timedelta(days=max_lag_days))
    return out


def build_market_weekly(curve_nom, curve_real, dates) -> pd.DataFrame:
    nom = asof_snapshot(curve_nom, dates).add_prefix("nom_").rename(
        columns={"nom_asof": "asof"})
    real = asof_snapshot(curve_real, dates).add_prefix("real_").rename(
        columns={"real_asof": "asof"})
    return nom.merge(real, on="asof")


def build_etf_weekly(etf: pd.DataFrame, dates) -> pd.DataFrame:
    snap = asof_snapshot(etf.reset_index(), dates).set_index("asof")
    px = snap.drop(columns="mkt_date")
    ret = px / px.shift(1) - 1
    out = ret.reset_index().melt(id_vars="asof", var_name="ticker", value_name="ret")
    return out.dropna()


# --------------------------------------------------------------------------- main
def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    h = loaders.load_hierarchy()
    pdl = loaders.load_pd_long()
    fred = loaders.load_fred()

    positions = build_positions(pdl, h)
    rec = build_reconciliation(pdl, positions, h)
    cov = build_coverage(positions)
    cn = build_curve_nominal(loaders.load_gsw_nominal(), fred)
    cr = build_curve_real(loaders.load_gsw_tips(), fred)
    dates = wednesdays(positions)
    mkt = build_market_weekly(cn, cr, dates)
    spreads = build_spreads(fred)
    etf = build_etf_weekly(loaders.load_etf(), dates)

    outputs = {"positions": positions, "reconciliation": rec, "coverage": cov,
               "curve_nominal": cn, "curve_real": cr, "market_weekly": mkt,
               "spreads": spreads, "etf_weekly": etf}
    for name, df in outputs.items():
        df.to_csv(PROCESSED / f"{name}.csv", index=False)
        print(f"{name:15s} {len(df):>8,} rows")

    # Quality report
    print("\nReconciliation (reported total - sum of buckets, USD mn):")
    q = rec.groupby("total_keyid")["diff"].agg(
        weeks="count", max_abs=lambda d: d.abs().max(),
        weeks_off=lambda d: int((d.abs() > 10).sum()))
    print(q.to_string())
    print(f"\nShare of gross positions in scope: median {cov['share_in_scope'].median():.1%}")
    stale = (mkt["asof"] - mkt["nom_mkt_date"]).dt.days
    print(f"Weeks without a same-day curve: {(stale > 0).sum()} (max lag {stale.max()} days)")


if __name__ == "__main__":
    main()
