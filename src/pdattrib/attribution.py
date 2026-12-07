"""Weekly P&L attribution for the Treasury book (bills, coupons, FRNs, TIPS).

For every week t -> t+1 (Wednesday to Wednesday) and every bucket:

1. Build the representative portfolio at t: a par-bond ladder across the bucket's maturity
   range, worth exactly the reported market value MV_t (see pricing.Bonds.par_ladder).
2. Value it four ways (dt = days / 365.25):
       V0     today, on today's curve                                     (= MV_t)
       Vcarry each cash flow keeps today's zero rate, but is dt closer
       Vroll  dt later on today's curve (curve unchanged: "roll-down")
       V1     dt later on next week's curve                               (full revaluation)
3. P&L components
       carry      = Vcarry - V0       interest earned at today's yields
       rolldown   = Vroll - Vcarry    gain from sliding down an upward-sloping curve
       financing  = -MV_t * r_repo * days/360   (longs pay repo, shorts earn it)
       inflation  = TIPS only: index-ratio accrual
       kr_<tenor> = -KR_k * dz_k      first-order effect of the move at each key tenor
       convexity  = second-order effect
       residual   = (V1 - Vroll) - sum(kr) - convexity
   so that  carry + rolldown + inflation + market_full + financing = total P&L.

FRNs: coupon resets weekly, so price risk is ignored; P&L = (3M bill rate - repo) * MV * dt.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .curves import PARAMS, NominalCurve, RealCurve
from .pricing import (BP, KEY_TENORS_NOMINAL, KEY_TENORS_REAL, Bonds, discount,
                      explain_move, ladder_maturities, risk_measures, value)

LADDER_STEP = {"bill": 1 / 12, "coupon": 0.25, "tips": 0.25}


def kind_of(row) -> str:
    if row["asset_class"] != "UST":
        raise ValueError(f"not a Treasury bucket: {row['keyid']}")
    return {"Bills": "bill", "Coupons": "coupon", "TIPS": "tips", "FRN": "frn"}[row["sub_class"]]


# --------------------------------------------------------------------------- inputs
def curves_from_row(r) -> tuple[NominalCurve, RealCurve]:
    nom = NominalCurve({k: r[f"nom_{k}"] for k in PARAMS},
                       {1 / 12: r["nom_z_1mo"], 0.25: r["nom_z_3mo"], 0.5: r["nom_z_6mo"]})
    real = RealCurve({k: r[f"real_{k}"] for k in PARAMS}, float(r["real_slope_20_30"]))
    return nom, real


def financing_rates(spreads: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.Series:
    """Overnight funding rate (decimal) on or before each date: SOFR from its start in
    April 2018, the effective fed funds rate before that."""
    w = spreads.pivot(index="date", columns="series", values="value").sort_index()
    rate = w["SOFR"].combine_first(w["DFF"]).dropna()
    return rate.reindex(rate.index.union(dates)).ffill().reindex(dates)


def reference_cpi(cpi_monthly: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
    """TIPS reference CPI (Treasury rule): for a date in month M, interpolate linearly between
    CPI-U NSA of month M-3 (on day 1) and month M-2 (on the first of the next month)."""
    cpi = cpi_monthly.copy()
    cpi.index = cpi.index.to_period("M")
    out = []
    for d in dates:
        p = d.to_period("M")
        a, b = cpi.get(p - 3, np.nan), cpi.get(p - 2, np.nan)
        out.append(a + (d.day - 1) / d.days_in_month * (b - a))
    return pd.Series(out, index=dates).ffill()


# --------------------------------------------------------------------------- one bucket-week
def _value_const_zero(bonds: Bonds, curve, shift: float) -> float:
    """Each cash flow discounted at its original zero rate over the shortened time."""
    t = np.where(bonds.mask, bonds.T, 1.0)
    z = curve.zero(t.reshape(-1)).reshape(t.shape)
    tau = np.maximum(bonds.T - shift, 0.0)
    pv = np.where(bonds.mask, bonds.CF * np.exp(-z * tau), 0.0)
    return float((bonds.face * pv.sum(axis=1)).sum())


def bucket_week(kind, lo, hi, mv, curves0, curves1, dt, days, r_fin, r_bill,
                infl_ratio=1.0):
    """P&L components and start-of-week risk for one bucket and one week."""
    out = {"mv": mv, "financing": -mv * r_fin * days / 360.0}
    if kind == "frn":
        out.update(carry=mv * r_bill * dt, rolldown=0.0, inflation=0.0, convexity=0.0,
                   residual=0.0, market_full=0.0, dv01=0.0)
        return out, None

    real = kind == "tips"
    c0, c1 = (curves0[1], curves1[1]) if real else (curves0[0], curves1[0])
    keys = KEY_TENORS_REAL if real else KEY_TENORS_NOMINAL
    mats = ladder_maturities(lo, hi, LADDER_STEP[kind])
    bonds = Bonds.par_ladder(mats, c0, mv, coupon=(kind != "bill"))

    v0 = value(bonds, c0).sum()
    vcarry = _value_const_zero(bonds, c0, dt)
    vroll = value(bonds, c0, shift=dt).sum()
    v1 = value(bonds, c1, shift=dt).sum()

    dz = c1.zero(keys) - c0.zero(keys)
    first, second = explain_move(bonds, c0, dz, keys, dt)
    market_full = v1 - vroll

    prefix = "rkr_" if real else "kr_"
    out.update(carry=vcarry - v0, rolldown=vroll - vcarry, market_full=market_full,
               convexity=second, residual=market_full - first.sum() - second,
               inflation=(infl_ratio - 1.0) * v1 if real else 0.0)
    out.update({f"{prefix}{k:g}": f for k, f in zip(keys, first)})

    risk = risk_measures(bonds, c0, keys)
    out["dv01"] = risk["dv01"]
    risk_row = {"mv": mv, "dv01": risk["dv01"], "convexity_bp2": risk["convexity_bp2"],
                "curve": "real" if real else "nominal"}
    risk_row.update({f"kr01_{k:g}": v for k, v in zip(keys, risk["kr01"])})
    return out, risk_row


# --------------------------------------------------------------------------- full history
def run_treasury(positions: pd.DataFrame, market: pd.DataFrame, spreads: pd.DataFrame,
                 cpi: pd.Series, start: str | None = None, end: str | None = None):
    """Weekly attribution for all in-scope Treasury buckets.
    Returns (pnl, risk) data frames, one row per week x bucket."""
    ust = positions[(positions["asset_class"] == "UST") & positions["in_scope"]].copy()
    dates = pd.DatetimeIndex(sorted(market["asof"].unique()))
    if start:
        dates = dates[dates >= start]
    if end:
        dates = dates[dates <= end]
    mkt = market.set_index("asof")
    r_fin = financing_rates(spreads, dates)
    ref = reference_cpi(cpi, dates)

    pnl_rows, risk_rows = [], []
    pos_by_date = {d: g for d, g in ust.groupby("asof")}
    for d0, d1 in zip(dates[:-1], dates[1:]):
        days = (d1 - d0).days
        dt = days / 365.25
        cur0, cur1 = curves_from_row(mkt.loc[d0]), curves_from_row(mkt.loc[d1])
        r_bill = float(mkt.loc[d0, "nom_z_3mo"])
        infl = float(ref[d1] / ref[d0])
        for _, p in pos_by_date.get(d0, pd.DataFrame()).iterrows():
            kind = kind_of(p)
            res, risk = bucket_week(kind, p["mat_lo_y"], p["mat_hi_y"], p["mv_musd"],
                                    cur0, cur1, dt, days, float(r_fin[d0]), r_bill, infl)
            meta = {"asof": d0, "asof_end": d1, "keyid": p["keyid"],
                    "asset_class": p["asset_class"], "sub_class": p["sub_class"],
                    "bucket": p["bucket"], "bucket_harmonised": p["bucket_harmonised"]}
            pnl_rows.append({**meta, **res})
            if risk is not None:
                risk_rows.append({**meta, **risk})

    pnl = pd.DataFrame(pnl_rows).fillna({c: 0.0 for c in ("inflation",)})
    kr_cols = [c for c in pnl if c.startswith(("kr_", "rkr_"))]
    pnl[kr_cols] = pnl[kr_cols].fillna(0.0)
    pnl["rates"] = pnl[kr_cols].sum(axis=1)
    pnl["total"] = pnl[["carry", "rolldown", "inflation", "market_full", "financing"]].sum(axis=1)
    return pnl, pd.DataFrame(risk_rows)


def key_rate_moves(market: pd.DataFrame) -> pd.DataFrame:
    """Weekly zero-rate changes (bp) at the key tenors, keyed by the week's start date.
    Columns dz_n_<tenor> for the nominal curve and dz_r_<tenor> for the real curve."""
    mkt = market.set_index("asof").sort_index()
    dates = mkt.index
    rows = []
    for d0, d1 in zip(dates[:-1], dates[1:]):
        (n0, r0), (n1, r1) = curves_from_row(mkt.loc[d0]), curves_from_row(mkt.loc[d1])
        row = {"asof": d0, "asof_end": d1}
        row.update({f"dz_n_{k:g}": v for k, v in
                    zip(KEY_TENORS_NOMINAL, (n1.zero(KEY_TENORS_NOMINAL)
                                             - n0.zero(KEY_TENORS_NOMINAL)) / BP)})
        row.update({f"dz_r_{k:g}": v for k, v in
                    zip(KEY_TENORS_REAL, (r1.zero(KEY_TENORS_REAL)
                                          - r0.zero(KEY_TENORS_REAL)) / BP)})
        rows.append(row)
    return pd.DataFrame(rows)


FACTOR_GROUPS = {
    "carry": ["carry"], "rolldown": ["rolldown"], "inflation": ["inflation"],
    "financing": ["financing"], "rates": ["rates"], "spread": ["spread"],
    "convexity": ["convexity"],
    "residual": ["residual"],
}


def aggregate(pnl: pd.DataFrame, level: list[str], freq: str | None = None) -> pd.DataFrame:
    """Sum P&L components over the hierarchy, e.g. level=['asset_class','sub_class'].
    freq='QE' or 'YE' also sums over calendar periods (by week-end date)."""
    cols = list(FACTOR_GROUPS) + ["total"]
    keys = list(level)
    df = pnl.copy()
    if "spread" not in df:
        df["spread"] = 0.0
    if freq:
        df["period"] = df["asof_end"].dt.to_period(freq.rstrip("E"))
        keys = ["period"] + keys
    else:
        keys = ["asof"] + keys
    return df.groupby(keys)[cols].sum().reset_index()
