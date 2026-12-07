"""Stress scenarios on the latest published book, with full revaluation.

Each in-scope bucket is rebuilt as its representative par ladder on the curve of the latest
position date and repriced instantly on a shocked curve. Two kinds of shock:

    historical    the change of the whole zero curve (nominal and real) between the start
                  and the end date of a past episode, applied to today's curve. Credit
                  spreads are shocked only where ICE spread data exist (from Oct 2023).
    hypothetical  stylised curve moves defined by points (2y, 10y, 30y), interpolated
                  linearly in maturity and flat outside; the real (TIPS) curve gets the same
                  shift (breakeven inflation unchanged); credit spread shocks in bp.

Reported per bucket: full-revaluation P&L and its first-order (DV01/CS01) estimate. The gap
between them is the non-linearity (convexity) that a duration-only view misses.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .attribution import LADDER_STEP as UST_STEP
from .attribution import curves_from_row, kind_of
from .corporates import (HY_SPREAD_SERIES, IG_SPREAD_KNOTS, IG_SPREAD_SERIES, SpreadCurve,
                         spread_curve)
from .curves import PARAMS, NominalCurve, RealCurve
from .pricing import BP, Bonds, ladder_maturities, value

HISTORICAL = {
    "2013 taper tantrum": ("2013-05-01", "2013-09-05"),
    "Mar 2020 dash for cash": ("2020-03-09", "2020-03-18"),
    "2022 hiking cycle": ("2021-12-31", "2022-10-21"),
    "Mar 2023 bank stress": ("2023-03-08", "2023-03-17"),
    "Apr 2025 tariff sell-off": ("2025-04-04", "2025-04-11"),
}
# (rate shift in bp at 2y, 10y, 30y), IG spread shift bp, HY spread shift bp
HYPOTHETICAL = {
    "Parallel +100bp": ((100, 100, 100), 0, 0),
    "Parallel -100bp": ((-100, -100, -100), 0, 0),
    "Bear steepener": ((25, 75, 100), 0, 0),
    "Bull flattener": ((-25, -75, -100), 0, 0),
    "Bear flattener": ((100, 50, 25), 0, 0),
    "Credit widening": ((0, 0, 0), 50, 200),
    "Risk-off (rally + wider spreads)": ((-50, -50, -50), 100, 300),
}
SHOCK_KNOTS = np.array([2.0, 10.0, 30.0])


@dataclass
class Shifted:
    """A curve plus a maturity-dependent shift (decimal)."""
    base: object
    shift: object  # callable m -> decimal

    def zero(self, m):
        m = np.asarray(m, dtype=float)
        return self.base.zero(m) + self.shift(m)


def curves_on(curve_nom: pd.DataFrame, curve_real: pd.DataFrame, date) -> tuple:
    """Nominal and real curves on the last available day on or before `date`."""
    n = curve_nom[curve_nom["date"] <= pd.Timestamp(date)].iloc[-1]
    r = curve_real[curve_real["date"] <= pd.Timestamp(date)].iloc[-1]
    nom = NominalCurve({k: n[k] for k in PARAMS},
                       {1 / 12: n["z_1mo"], 0.25: n["z_3mo"], 0.5: n["z_6mo"]})
    real = RealCurve({k: r[k] for k in PARAMS}, float(r["slope_20_30"]))
    return nom, real


def spreads_on(spreads_wide: pd.DataFrame, date):
    """ICE spreads on the last day on or before `date`, or None if not available."""
    s = spreads_wide[IG_SPREAD_SERIES + [HY_SPREAD_SERIES]].dropna()
    s = s[s.index <= pd.Timestamp(date)]
    return None if s.empty or (pd.Timestamp(date) - s.index[-1]).days > 5 else s.iloc[-1]


def _ladder(row, curve):
    kind = "corp" if row["asset_class"] == "Corporate" else kind_of(row)
    if kind == "frn":
        return None
    step = UST_STEP.get(kind, 0.25)
    lo, hi = max(row["mat_lo_y"], 0.0), row["mat_hi_y"]
    mats = ladder_maturities(lo, hi, step) if hi - lo >= step else np.array([hi])
    return Bonds.par_ladder(mats, curve, row["mv_musd"], coupon=(kind != "bill"))


def _first_order(bonds, curve, shift_fn) -> float:
    """-sum CF D tau dz(tau): the DV01/CS01 (duration) estimate of the value change."""
    t = np.where(bonds.mask, bonds.T, 1.0)
    pv = np.where(bonds.mask, bonds.CF * np.exp(-curve.zero(t.reshape(-1)).reshape(t.shape) * t),
                  0.0) * bonds.face[:, None]
    dz = np.where(bonds.mask, shift_fn(t.reshape(-1)).reshape(t.shape), 0.0)
    return float(-(pv * t * dz).sum())


def run_stress(positions, market, curve_nom, curve_real, spreads, asof=None) -> pd.DataFrame:
    pos = positions[positions["in_scope"] & positions["asset_class"].isin(["UST", "Corporate"])]
    asof = pd.Timestamp(asof) if asof else pos["asof"].max()
    book = pos[pos["asof"] == asof]
    nom0, real0 = curves_from_row(market.set_index("asof").loc[asof])
    sw = spreads.pivot(index="date", columns="series", values="value").sort_index()
    s0 = spreads_on(sw, asof)

    scenarios = []
    for name, (d0, d1) in HISTORICAL.items():
        n0, r0 = curves_on(curve_nom, curve_real, d0)
        n1, r1 = curves_on(curve_nom, curve_real, d1)
        a, b = spreads_on(sw, d0), spreads_on(sw, d1)
        ig = None if a is None or b is None else (b[IG_SPREAD_SERIES] - a[IG_SPREAD_SERIES]).to_numpy(float)
        hy = None if a is None or b is None else float(b[HY_SPREAD_SERIES] - a[HY_SPREAD_SERIES])
        scenarios.append((name, "historical",
                          (lambda m, n0=n0, n1=n1: n1.zero(m) - n0.zero(m)),
                          (lambda m, r0=r0, r1=r1: r1.zero(m) - r0.zero(m)), ig, hy))
    for name, (pts, ig_bp, hy_bp) in HYPOTHETICAL.items():
        f = (lambda m, pts=pts: np.interp(np.asarray(m, float), SHOCK_KNOTS, np.array(pts) * BP))
        scenarios.append((name, "hypothetical", f, f,
                          np.full(len(IG_SPREAD_KNOTS), ig_bp * BP), hy_bp * BP))

    rows = []
    for name, kind, f_nom, f_real, ig, hy in scenarios:
        for _, p in book.iterrows():
            corp = p["asset_class"] == "Corporate"
            if corp:
                base = spread_curve(nom0, s0, p["sub_class"])
                if p["sub_class"] == "HY":
                    ds = (lambda m, h=hy: np.full(np.shape(m), 0.0 if h is None else h))
                else:
                    ds = (lambda m, g=ig: np.zeros(np.shape(m)) if g is None
                          else np.interp(np.asarray(m, float), IG_SPREAD_KNOTS, g))
                shift = (lambda m, f=f_nom, ds=ds: f(m) + ds(m))
            else:
                real = kind_of(p) == "tips"
                base = real0 if real else nom0
                shift = f_real if real else f_nom
            bonds = _ladder(p, base)
            if bonds is None:
                full = first = 0.0
            else:
                full = float(value(bonds, Shifted(base, shift)).sum() - value(bonds, base).sum())
                first = _first_order(bonds, base, shift)
            rows.append({"scenario": name, "type": kind, "asof": asof, "keyid": p["keyid"],
                         "asset_class": p["asset_class"], "sub_class": p["sub_class"],
                         "bucket": p["bucket"], "mv": p["mv_musd"], "pnl_full": full,
                         "pnl_first_order": first,
                         "spread_shocked": (not corp) or (ig is not None)})
    out = pd.DataFrame(rows)
    out["nonlinearity"] = out["pnl_full"] - out["pnl_first_order"]
    return out
