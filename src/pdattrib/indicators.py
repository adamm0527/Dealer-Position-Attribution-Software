"""Performance indicators for any node of the product hierarchy and any period.

Inputs are the weekly bucket tables from the attribution run:
    pnl   one row per week x bucket with P&L components (USD mn)
    risk  one row per week x bucket with mv, dv01 and key-rate DV01s (USD mn per bp)
    moves weekly key-rate changes in bp (attribution.key_rate_moves)

All indicators are defined in docs/methodology.md, section 7.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WEEKS_PER_YEAR = 365.25 / 7
NET_CARRY = ["carry", "rolldown", "inflation", "financing"]


def _exposure_columns(risk: pd.DataFrame) -> pd.DataFrame:
    """Key-rate DV01s with curve-specific names: kr01_n_<tenor> (nominal) and kr01_r_<tenor>
    (real), so nominal and real exposures to the same tenor are never added together."""
    from .pricing import KEY_TENORS_NOMINAL, KEY_TENORS_REAL
    out = risk[["asof", "keyid"]].copy()
    for curve, tag, keys in (("nominal", "n", KEY_TENORS_NOMINAL),
                             ("real", "r", KEY_TENORS_REAL)):
        sel = risk["curve"] == curve
        for k in keys:
            out[f"kr01_{tag}_{k:g}"] = np.where(sel, risk[f"kr01_{k:g}"], 0.0)
    return out.fillna(0.0)


def weekly_node_series(pnl, risk, moves, keys: dict) -> pd.DataFrame:
    """Weekly series for one node: P&L, components, gross MV, DV01, and static/timing split of
    the first-order rates P&L. `keys` selects the node, e.g. {'sub_class': 'Coupons'}."""
    sel = np.ones(len(pnl), dtype=bool)
    for k, v in keys.items():
        sel &= (pnl[k] == v).to_numpy()
    p = pnl[sel]
    if "spread" not in p:
        p = p.assign(spread=0.0)
    w = p.groupby("asof").agg(
        pnl=("total", "sum"), rates=("rates", "sum"), convexity=("convexity", "sum"),
        residual=("residual", "sum"), spread=("spread", "sum"),
        carry=("carry", "sum"), rolldown=("rolldown", "sum"),
        inflation=("inflation", "sum"), financing=("financing", "sum"),
        net_mv=("mv", "sum"), gross_mv=("mv", lambda s: s.abs().sum()), dv01=("dv01", "sum"))
    w["net_carry"] = w[NET_CARRY].sum(axis=1)

    # timing decomposition (needs exposures and curve moves)
    ex = _exposure_columns(risk[risk["keyid"].isin(p["keyid"].unique())])
    ex = ex[ex["asof"].isin(w.index)].groupby("asof").sum(numeric_only=True)
    kr_cols = [c for c in ex if c.startswith("kr01_")]
    dz = moves.set_index("asof").reindex(ex.index)
    dz_cols = ["dz_" + c[5:] for c in kr_cols]
    KR, DZ = ex[kr_cols].to_numpy(), dz[dz_cols].to_numpy()
    if len(KR) == 0:  # no rate exposure (e.g. FRNs)
        w[["rates_first_order", "rates_static", "rates_timing"]] = 0.0
        return w
    w["rates_first_order"] = pd.Series(-(KR * DZ).sum(axis=1), index=ex.index)
    w["rates_static"] = pd.Series(-(KR.mean(axis=0) * DZ).sum(axis=1), index=ex.index)
    w["rates_timing"] = w["rates_first_order"] - w["rates_static"]
    return w.fillna({"rates_first_order": 0.0, "rates_static": 0.0, "rates_timing": 0.0})


def max_drawdown(cum: pd.Series) -> float:
    return float((cum.cummax() - cum).max())


def summarise(w: pd.DataFrame, book_pnl: pd.Series) -> dict:
    """Indicators from a node's weekly series `w` and the whole book's weekly P&L."""
    n = len(w)
    years = n / WEEKS_PER_YEAR
    pnl = w["pnl"]
    g, dv01 = w["gross_mv"].mean(), w["dv01"].mean()
    book = book_pnl.reindex(w.index).fillna(0.0)
    sd = pnl.std()
    timing = w["rates_timing"]
    t_se = timing.std() / np.sqrt(n) if n > 1 else np.nan
    return {
        "weeks": n,
        "pnl_total": pnl.sum(),
        "pnl_per_year": pnl.sum() / years,
        "avg_gross_mv": g,
        "avg_net_mv": w["net_mv"].mean(),
        "avg_dv01": dv01,
        "return_on_gross_pct": 100 * pnl.sum() / g / years if g else np.nan,
        "vol_ann": sd * np.sqrt(WEEKS_PER_YEAR),
        "sharpe": pnl.mean() / sd * np.sqrt(WEEKS_PER_YEAR) if sd else np.nan,
        "max_drawdown": max_drawdown(pnl.cumsum()),
        "hit_ratio": (pnl > 0).mean(),
        "pnl_per_dv01_bp": pnl.sum() / dv01 if dv01 > 1e-9 else np.nan,
        "carry_breakeven_bp_wk": (w["net_carry"].mean() / dv01) if dv01 > 1e-9 else np.nan,
        "net_carry_total": w["net_carry"].sum(),
        "rates_total": w["rates"].sum(),
        "spread_total": w["spread"].sum(),
        "pnl_share": pnl.sum() / book.sum() if book.sum() else np.nan,
        "risk_share": np.cov(pnl, book)[0, 1] / book.var() if book.var() else np.nan,
        "timing_total": timing.sum(),
        "static_total": w["rates_static"].sum(),
        "timing_tstat": timing.mean() / t_se if t_se else np.nan,
    }


def indicator_table(pnl, risk, moves, level: list[str], by_year: bool = False) -> pd.DataFrame:
    """Indicators for every node at `level` (e.g. [] for the whole book, ['sub_class'],
    ['sub_class', 'bucket']), over the full sample or per calendar year."""
    pnl = pnl.assign(year=pnl["asof_end"].dt.year)
    periods = sorted(pnl["year"].unique()) if by_year else [None]
    nodes = pnl[level].drop_duplicates().to_dict("records") if level else [{}]
    rows = []
    for per in periods:
        sub_pnl = pnl if per is None else pnl[pnl["year"] == per]
        book = sub_pnl.groupby("asof")["total"].sum()
        for node in nodes:
            if not ((sub_pnl[list(node)] == pd.Series(node)).all(axis=1).any() if node else True):
                continue
            w = weekly_node_series(sub_pnl, risk, moves, node)
            if len(w) < 4:
                continue
            row = {"period": "all" if per is None else int(per), **node, **summarise(w, book)}
            rows.append(row)
    return pd.DataFrame(rows)
