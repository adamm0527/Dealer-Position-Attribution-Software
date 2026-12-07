"""Read raw downloads into tidy pandas frames. No business logic here."""
from __future__ import annotations

import io

import pandas as pd

from .paths import RAW, REFERENCE


def load_hierarchy() -> pd.DataFrame:
    h = pd.read_csv(REFERENCE / "hierarchy.csv", keep_default_na=False,
                    dtype={"mat_lo_y": str, "mat_hi_y": str})
    h["in_scope"] = h["in_scope"].astype(str).str.lower().map({"true": True, "false": False})
    if h["in_scope"].isna().any():
        raise ValueError("hierarchy.csv: in_scope must be True or False on every row")
    for c in ("mat_lo_y", "mat_hi_y"):
        h[c] = pd.to_numeric(h[c], errors="coerce")
    return h


def load_pd_long() -> pd.DataFrame:
    """All NY Fed primary-dealer series: asof (Timestamp), keyid, value (USD millions)."""
    df = pd.read_csv(RAW / "nyfed" / "pd_timeseries_long.csv", parse_dates=["asof"])
    return df.dropna(subset=["value"])


def _read_fed_csv(path) -> pd.DataFrame:
    """Fed yield-curve CSVs have a free-text preamble before the 'Date,...' header."""
    text = path.read_text()
    start = text.index("\nDate,") + 1
    df = pd.read_csv(io.StringIO(text[start:]), parse_dates=["Date"], na_values=["NA"])
    return df.rename(columns={"Date": "date"}).set_index("date").sort_index()


def load_gsw_nominal() -> pd.DataFrame:
    """Gurkaynak-Sack-Wright nominal curve: Svensson parameters plus SVENYxx zero yields
    (percent, continuously compounded), indexed by date."""
    return _read_fed_csv(RAW / "fed" / "gsw_nominal.csv")


def load_gsw_tips() -> pd.DataFrame:
    """Gurkaynak-Sack-Wright TIPS real curve: parameters plus TIPSYxx real zero yields."""
    return _read_fed_csv(RAW / "fed" / "gsw_tips.csv")


def load_fred() -> pd.DataFrame:
    """FRED series in wide form (date x series), values as published (mostly percent)."""
    f = pd.read_csv(RAW / "fred" / "fred_long.csv", parse_dates=["date"])
    return f.pivot(index="date", columns="series", values="value").sort_index()


def load_etf() -> pd.DataFrame:
    """ETF adjusted close prices (dividends reinvested), wide: date x ticker."""
    e = pd.read_csv(RAW / "etf" / "etf_prices_long.csv", parse_dates=["date"])
    return e.pivot(index="date", columns="ticker", values="adj_close").sort_index()
