"""Validation of the attribution model.

1. FRTB P&L attribution test (Basel MAR32), applied to the market-move part of the P&L:
       HPL  ("hypothetical P&L")      = full revaluation:  V1 - Vroll
       RTPL ("risk-theoretical P&L")  = sum of key-rate terms (+ convexity)
   Spearman rank correlation and the Kolmogorov-Smirnov distance between the two weekly
   series. Zones: green if rho > 0.80 and KS < 0.09; red if rho < 0.70 or KS > 0.12;
   amber otherwise.
2. Market consistency: modelled unfunded weekly return of a bucket vs the total return of
   an ETF holding similar bonds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

ETF_MAP = {
    "PDPOSGS-B": "SHV", "PDPOSGS-BFRN": "TFLO",
    "PDPOSGSC-L2": "SHY", "PDPOSGSC-G2L3": "SHY", "PDPOSGSC-G3L6": "IEI",
    "PDPOSGSC-G6L7": "IEI", "PDPOSGSC-G7L11": "IEF", "PDPOSGSC-G11": "TLH",
    "PDPOSGSC-G11L21": "TLH", "PDPOSGSC-G21": "TLT",
    "PDPOSTIPS-L2": "STIP", "PDPOSTIPS-G2": "STIP", "PDPOSTIPS-G6L11": "TIP",
    "PDPOSTIPS-G11": "LTPZ",
    "PDPOSCSBND-G13": "IGSB", "PDPOSCSBND-G5L10": "IGIB", "PDPOSCSBND-G10": "IGLB",
    "PDPOSCSBND-BELG13": "HYG",
}


def pla_zone(rho: float, ks: float) -> str:
    if rho < 0.70 or ks > 0.12:
        return "red"
    if rho > 0.80 and ks < 0.09:
        return "green"
    return "amber"


def pla_test(hpl: pd.Series, rtpl: pd.Series) -> dict:
    ok = hpl.notna() & rtpl.notna()
    h, r = hpl[ok], rtpl[ok]
    rho = stats.spearmanr(h, r).statistic
    ks = stats.ks_2samp(h, r).statistic
    return {"weeks": int(ok.sum()), "spearman": rho, "ks": ks, "zone": pla_zone(rho, ks)}


def run_pla(pnl: pd.DataFrame, level: list[str]) -> pd.DataFrame:
    """PLA test per group; compares full revaluation with first-order and with
    first+second-order risk-based P&L."""
    rows = []
    pnl = pnl.assign(spread=pnl["spread"] if "spread" in pnl else 0.0)
    pnl["rates"] = pnl["rates"] + pnl["spread"].fillna(0.0)  # credit spread is a risk factor too
    for key, g in pnl[pnl["market_full"] != 0].groupby(level):
        w = g.groupby("asof")[["market_full", "rates", "convexity"]].sum()
        key = key if isinstance(key, tuple) else (key,)
        for label, rtpl in (("first order", w["rates"]),
                            ("first + second order", w["rates"] + w["convexity"])):
            res = pla_test(w["market_full"], rtpl)
            rows.append({**dict(zip(level, key)), "rtpl": label, **res})
    return pd.DataFrame(rows)


def etf_comparison(pnl: pd.DataFrame, etf_weekly: pd.DataFrame) -> pd.DataFrame:
    """Weekly modelled bucket return (before financing) vs ETF total return."""
    p = pnl.copy()
    p["ret_model"] = (p[["carry", "rolldown", "inflation", "market_full"]].sum(axis=1)
                      / p["mv"])
    p = p[p["mv"].abs() > 100]  # tiny positions give noisy returns; not used for returns
    p["ticker"] = p["keyid"].map(ETF_MAP)
    # etf_weekly is keyed by the END date of the week
    e = etf_weekly.rename(columns={"asof": "asof_end", "ret": "ret_etf"})
    m = p.merge(e, on=["asof_end", "ticker"], how="inner")
    rows = []
    for (key, tic), g in m.groupby(["keyid", "ticker"]):
        x, y = g["ret_model"], g["ret_etf"]
        beta = np.cov(y, x)[0, 1] / np.var(x, ddof=1)
        rows.append({"keyid": key, "bucket": g["bucket"].iloc[0],
                     "sub_class": g["sub_class"].iloc[0], "etf": tic, "weeks": len(g),
                     "corr": x.corr(y), "beta_etf_on_model": beta,
                     "vol_model_ann": x.std() * np.sqrt(52),
                     "vol_etf_ann": y.std() * np.sqrt(52),
                     "tracking_error_ann": (y - x).std() * np.sqrt(52),
                     "mean_diff_ann": (y - x).mean() * 52})
    return pd.DataFrame(rows)
