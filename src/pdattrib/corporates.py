"""Weekly P&L attribution for corporate bonds (investment grade by maturity, high yield).

A corporate bond is priced on the Treasury zero curve plus a credit spread:
    z_corp(m) = z_treasury(m) + s(m)
Investment grade: s(m) is interpolated between the ICE BofA option-adjusted spreads of the
maturity buckets 1-3y, 3-5y, 5-7y, 7-10y, 10-15y and 15y+ (placed at 2, 4, 6, 8.5, 12.5 and
22 years; flat outside). High yield: one flat spread, the ICE BofA US High Yield index OAS.

Weekly P&L for one bucket (same steps as the Treasury engine, attribution.py):
    carry, roll-down, financing                as for Treasuries (spread carry included)
    kr_<tenor>  = -KR_k * dz_k                 Treasury curve moves at the key tenors
    spread      = -sum CF D tau ds(tau)        first-order effect of the spread change
    convexity   = 1/2 sum CF D tau^2 (dz(tau) + ds(tau))^2
    residual    = full revaluation - all of the above

Spread data on FRED covers only the last three years, so corporates start in October 2023.
Defaults and rating migration are not modelled: they show up only through spread moves.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .attribution import _value_const_zero, curves_from_row, financing_rates
from .pricing import (BP, KEY_TENORS_NOMINAL, Bonds, hat_weights, ladder_maturities,
                      sensitivities, value)

IG_SPREAD_SERIES = ["BAMLC1A0C13Y", "BAMLC2A0C35Y", "BAMLC3A0C57Y", "BAMLC4A0C710Y",
                    "BAMLC7A0C1015Y", "BAMLC8A0C15PY"]
IG_SPREAD_KNOTS = np.array([2.0, 4.0, 6.0, 8.5, 12.5, 22.0])
HY_SPREAD_SERIES = "BAMLH0A0HYM2"
LADDER_STEP = 0.25


@dataclass
class SpreadCurve:
    """Treasury zero curve plus a credit-spread term structure (decimals)."""
    base: object
    knots: np.ndarray
    spreads: np.ndarray

    def spread(self, m):
        return np.interp(np.asarray(m, dtype=float), self.knots, self.spreads)

    def zero(self, m):
        m = np.asarray(m, dtype=float)
        return self.base.zero(m) + self.spread(m)


def spread_curve(base, spreads_row: pd.Series, grade: str) -> SpreadCurve:
    if grade == "HY":
        s = float(spreads_row[HY_SPREAD_SERIES])
        return SpreadCurve(base, np.array([1.0]), np.array([s]))
    return SpreadCurve(base, IG_SPREAD_KNOTS, spreads_row[IG_SPREAD_SERIES].to_numpy(float))


def corporate_bucket_week(lo, hi, mv, nom0, nom1, sc0: SpreadCurve, sc1: SpreadCurve,
                          dt, days, r_fin):
    keys = KEY_TENORS_NOMINAL
    lo_ = max(lo, 0.0)
    mats = ladder_maturities(lo_, hi, LADDER_STEP) if hi - lo_ >= LADDER_STEP else np.array([hi])
    bonds = Bonds.par_ladder(mats, sc0, mv, coupon=True)

    v0 = value(bonds, sc0).sum()
    vcarry = _value_const_zero(bonds, sc0, dt)
    vroll = value(bonds, sc0, shift=dt).sum()
    v1 = value(bonds, sc1, shift=dt).sum()
    market_full = v1 - vroll

    dz_keys = nom1.zero(keys) - nom0.zero(keys)
    G, pv, tau, W = sensitivities(bonds, sc0, keys, dt)
    first_rates = -G * dz_keys
    ds = sc1.spread(tau) - sc0.spread(tau)
    spread_first = float(-(pv * tau * ds).sum())
    dz_tot = W @ dz_keys + ds
    second = float(0.5 * (pv * tau ** 2 * dz_tot ** 2).sum())

    out = {"mv": mv, "carry": vcarry - v0, "rolldown": vroll - vcarry, "inflation": 0.0,
           "financing": -mv * r_fin * days / 360.0, "market_full": market_full,
           "spread": spread_first, "convexity": second,
           "residual": market_full - first_rates.sum() - spread_first - second}
    out.update({f"kr_{k:g}": f for k, f in zip(keys, first_rates)})

    G0, pv0, tau0, _ = sensitivities(bonds, sc0, keys, 0.0)
    cs01 = float((pv0 * tau0).sum() * BP)
    risk = {"mv": mv, "dv01": G0.sum() * BP, "cs01": cs01, "curve": "nominal",
            "convexity_bp2": float((pv0 * tau0 ** 2).sum() * BP ** 2)}
    risk.update({f"kr01_{k:g}": v * BP for k, v in zip(keys, G0)})
    out["dv01"] = risk["dv01"]
    return out, risk


def run_corporates(positions, market, spreads, start: str = "2023-10-18"):
    """Weekly attribution for in-scope corporate buckets from `start` (spread data)."""
    corp = positions[(positions["asset_class"] == "Corporate") & positions["in_scope"]]
    sp = spreads.pivot(index="date", columns="series", values="value").sort_index()
    needed = IG_SPREAD_SERIES + [HY_SPREAD_SERIES]
    sp = sp[needed].dropna()
    dates = pd.DatetimeIndex(sorted(market["asof"].unique()))
    dates = dates[dates >= start]
    # spread snapshot on or before each Wednesday (as-of join, at most 5 days stale)
    snap = pd.merge_asof(pd.DataFrame({"asof": dates}), sp.reset_index(), left_on="asof",
                         right_on="date", tolerance=pd.Timedelta(days=5)).set_index("asof")
    snap = snap.drop(columns="date")
    dates = pd.DatetimeIndex(snap.dropna().index)
    mkt = market.set_index("asof")
    r_fin = financing_rates(spreads, dates)
    pos_by_date = {d: g for d, g in corp.groupby("asof")}

    pnl_rows, risk_rows = [], []
    for d0, d1 in zip(dates[:-1], dates[1:]):
        days = (d1 - d0).days
        dt = days / 365.25
        nom0, nom1 = curves_from_row(mkt.loc[d0])[0], curves_from_row(mkt.loc[d1])[0]
        for _, p in pos_by_date.get(d0, pd.DataFrame()).iterrows():
            grade = p["sub_class"]
            sc0 = spread_curve(nom0, snap.loc[d0], grade)
            sc1 = spread_curve(nom1, snap.loc[d1], grade)
            res, risk = corporate_bucket_week(p["mat_lo_y"], p["mat_hi_y"], p["mv_musd"],
                                              nom0, nom1, sc0, sc1, dt, days,
                                              float(r_fin[d0]))
            meta = {"asof": d0, "asof_end": d1, "keyid": p["keyid"],
                    "asset_class": p["asset_class"], "sub_class": grade,
                    "bucket": p["bucket"], "bucket_harmonised": p["bucket_harmonised"]}
            pnl_rows.append({**meta, **res})
            risk_rows.append({**meta, **risk})
    pnl = pd.DataFrame(pnl_rows)
    kr_cols = [c for c in pnl if c.startswith("kr_")]
    pnl["rates"] = pnl[kr_cols].sum(axis=1)
    pnl["total"] = pnl[["carry", "rolldown", "inflation", "market_full", "financing"]].sum(axis=1)
    return pnl, pd.DataFrame(risk_rows)
