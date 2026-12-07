"""
Download all raw data used by the project into data/raw/.

Run from the project root:
    python scripts/download_data.py            # everything
    python scripts/download_data.py --only nyfed fed   # selected sources

Sources
-------
nyfed : NY Fed Primary Dealer Statistics (FR 2004), every published time series,
        weekly, millions of USD. Saved as one long table (asofdate, keyid, value)
        plus the metadata lists (series descriptions, series breaks, as-of dates).
fed   : Federal Reserve staff yield curves (Gurkaynak-Sack-Wright, Svensson model):
        feds200628.csv = nominal Treasury curve, feds200805.csv = TIPS real curve.
fred  : FRED daily/weekly series: Treasury constant-maturity yields, TIPS yields,
        funding rates, CPI, ICE BofA corporate spreads and total-return indices,
        Moody's yields, mortgage rates.
etf   : Bond ETF prices from Yahoo Finance (via yfinance), used only for validation.

Raw files are never edited by later steps; cleaning happens in the data layer.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "BME-onlab-research/0.1 (student project)"})

NYFED_API = "https://markets.newyorkfed.org/api/pd"

FED_CURVES = {
    "gsw_nominal.csv": "https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv",
    "gsw_tips.csv": "https://www.federalreserve.gov/data/yield-curve-tables/feds200805.csv",
}

FRED_SERIES = {
    # Treasury constant-maturity par yields (percent)
    "DGS1MO": "UST CMT 1M", "DGS3MO": "UST CMT 3M", "DGS6MO": "UST CMT 6M",
    "DGS1": "UST CMT 1Y", "DGS2": "UST CMT 2Y", "DGS3": "UST CMT 3Y",
    "DGS5": "UST CMT 5Y", "DGS7": "UST CMT 7Y", "DGS10": "UST CMT 10Y",
    "DGS20": "UST CMT 20Y", "DGS30": "UST CMT 30Y",
    # TIPS real yields (percent)
    "DFII5": "TIPS 5Y", "DFII7": "TIPS 7Y", "DFII10": "TIPS 10Y",
    "DFII20": "TIPS 20Y", "DFII30": "TIPS 30Y",
    # Funding rates (carry) and inflation (TIPS index ratio)
    "SOFR": "Secured Overnight Financing Rate", "DFF": "Effective Fed Funds",
    "CPIAUCNS": "CPI-U NSA (monthly)",
    # ICE BofA US corporate option-adjusted spreads (percent) - FRED keeps ~3 years
    "BAMLC0A0CM": "IG master OAS", "BAMLC1A0C13Y": "IG 1-3Y OAS",
    "BAMLC2A0C35Y": "IG 3-5Y OAS", "BAMLC3A0C57Y": "IG 5-7Y OAS",
    "BAMLC4A0C710Y": "IG 7-10Y OAS", "BAMLC7A0C1015Y": "IG 10-15Y OAS",
    "BAMLC8A0C15PY": "IG 15Y+ OAS", "BAMLH0A0HYM2": "HY master OAS",
    "BAMLC0A0CMEY": "IG master effective yield", "BAMLH0A0HYM2EY": "HY master effective yield",
    # ICE BofA total-return indices (validation only)
    "BAMLCC0A0CMTRIV": "IG master TR index", "BAMLCC1A013YTRIV": "IG 1-3Y TR index",
    "BAMLCC2A035YTRIV": "IG 3-5Y TR index", "BAMLCC3A057YTRIV": "IG 5-7Y TR index",
    "BAMLCC4A0710YTRIV": "IG 7-10Y TR index", "BAMLCC7A01015YTRIV": "IG 10-15Y TR index",
    "BAMLCC8A015PYTRIV": "IG 15Y+ TR index", "BAMLHYH0A0HYM2TRIV": "HY master TR index",
    # Long-history credit and mortgage proxies
    "DAAA": "Moody's Aaa corporate yield", "DBAA": "Moody's Baa corporate yield",
    "MORTGAGE30US": "Freddie Mac 30Y mortgage rate (weekly)",
    "MORTGAGE15US": "Freddie Mac 15Y mortgage rate (weekly)",
}

ETF_TICKERS = {
    # Treasuries by maturity (map onto the dealer maturity buckets)
    "BIL": "T-bills 1-3M", "SHV": "Treasury 0-1Y", "SHY": "Treasury 1-3Y",
    "IEI": "Treasury 3-7Y", "IEF": "Treasury 7-10Y", "TLH": "Treasury 10-20Y",
    "TLT": "Treasury 20Y+", "GOVT": "Treasury broad", "TFLO": "Treasury FRN",
    # TIPS
    "TIP": "TIPS broad", "STIP": "TIPS 0-5Y", "LTPZ": "TIPS 15Y+",
    # Credit, agency, MBS
    "IGSB": "IG corp 1-5Y", "IGIB": "IG corp 5-10Y", "IGLB": "IG corp 10Y+",
    "LQD": "IG corp broad", "HYG": "HY corp broad",
    "AGZ": "Agency debt", "MBB": "Agency MBS",
}


# --------------------------------------------------------------------------- helpers
def get(url: str, *, tries: int = 4, timeout: int = 60) -> requests.Response:
    """GET with simple exponential back-off."""
    for attempt in range(1, tries + 1):
        try:
            r = SESSION.get(url, timeout=timeout)
            if r.status_code == 200:
                return r
            msg = f"HTTP {r.status_code}"
        except requests.RequestException as exc:  # network hiccup
            msg = str(exc)
        if attempt < tries:
            time.sleep(2 ** attempt)
    raise RuntimeError(f"{url}: {msg}")


def save_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


# --------------------------------------------------------------------------- sources
FIRST_BREAK = "SBN2013"  # project history starts in April 2013


def download_nyfed(refresh: bool = False) -> list[str]:
    """Fetch every primary-dealer series, including codes retired at a series break.

    The list endpoint only shows codes of the current reporting form, so retired codes
    (e.g. PDPOSGSC-G11, Treasury coupons > 11y until Dec 2021) are discovered from the
    'latest' snapshot of each older series break.

    Without --refresh only codes missing from the existing file are fetched, so a re-run
    is quick. Use --refresh to re-download everything (e.g. to pick up new weeks).
    """
    out = RAW / "nyfed"
    long_path = out / "pd_timeseries_long.csv"
    errors: list[str] = []

    # Metadata lists
    meta = {}
    for name in ("timeseries", "seriesbreaks", "asof"):
        r = get(f"{NYFED_API}/list/{name}.json")
        save_bytes(out / f"list_{name}.json", r.content)
        meta[name] = r.json()

    series = meta["timeseries"]["pd"]["timeseries"]
    catalog = pd.DataFrame(series)
    current = set(catalog["keyid"])

    # Codes from older series breaks (each break's last published week)
    breaks = [b["seriesbreak"] for b in meta["seriesbreaks"]["pd"]["seriesbreaks"]]
    breaks = [b for b in breaks if b.startswith("SBN") and b >= FIRST_BREAK]
    legacy_rows = []
    for sb in breaks:
        try:
            snap = get(f"{NYFED_API}/latest/{sb}.json").json()["pd"]["timeseries"]
            for rec in snap:
                if rec["keyid"] not in current:
                    legacy_rows.append({"seriesbreak": sb, "keyid": rec["keyid"],
                                        "description": ""})
        except Exception as exc:
            errors.append(f"nyfed latest/{sb}: {exc}")
    legacy = pd.DataFrame(legacy_rows, columns=["seriesbreak", "keyid", "description"])
    # A retired code may appear in several breaks: keep the latest break it belongs to
    legacy = legacy.sort_values("seriesbreak").drop_duplicates("keyid", keep="last")
    catalog = pd.concat([catalog.assign(legacy=False), legacy.assign(legacy=True)],
                        ignore_index=True)
    keyids = sorted(set(catalog["keyid"]))
    print(f"  NY Fed: {len(current)} current + {len(legacy)} retired series codes")

    old = None
    if long_path.exists() and not refresh:
        old = pd.read_csv(long_path)
        keyids = [k for k in keyids if k not in set(old["keyid"])]
        print(f"  NY Fed: {len(keyids)} codes not yet downloaded")

    frames = []
    for i, key in enumerate(keyids, 1):
        try:
            data = get(f"{NYFED_API}/get/{key}.json").json()["pd"]["timeseries"]
            frames.append(pd.DataFrame(data, columns=["asofdate", "keyid", "value"]))
        except Exception as exc:  # keep going, report at the end
            errors.append(f"nyfed {key}: {exc}")
        if i % 25 == 0:
            print(f"    {i}/{len(keyids)}")
        time.sleep(0.2)  # be polite to the API

    if frames:
        new = pd.concat(frames, ignore_index=True)
        new = new.rename(columns={"asofdate": "asof"})[["asof", "keyid", "value"]]
        # Values arrive as strings; "*" or blanks mean suppressed / not available.
        new["value"] = pd.to_numeric(new["value"], errors="coerce")
    else:
        new = pd.DataFrame(columns=["asof", "keyid", "value"])
    df = new if old is None else pd.concat([old, new], ignore_index=True)
    df = df.sort_values(["keyid", "asof"]).reset_index(drop=True)
    df.to_csv(long_path, index=False)

    catalog.to_csv(out / "pd_series_catalog.csv", index=False)
    print(f"  NY Fed: {len(df):,} observations in {df['keyid'].nunique()} series, "
          f"{df['asof'].min()} .. {df['asof'].max()}")
    return errors


def download_fed() -> list[str]:
    errors = []
    for fname, url in FED_CURVES.items():
        try:
            r = get(url, timeout=180)
            save_bytes(RAW / "fed" / fname, r.content)
            print(f"  Fed curve {fname}: {len(r.content) / 1e6:.1f} MB")
        except Exception as exc:
            errors.append(f"fed {fname}: {exc}")
    return errors


def download_fred() -> list[str]:
    errors = []
    frames = []
    for sid in FRED_SERIES:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
        try:
            r = get(url)
            df = pd.read_csv(io.StringIO(r.text))
            df.columns = ["date", "value"]  # first column is the date whatever its header
            df["value"] = pd.to_numeric(df["value"], errors="coerce")  # "." = missing
            df["series"] = sid
            frames.append(df)
        except Exception as exc:
            errors.append(f"fred {sid}: {exc}")
        time.sleep(0.3)
    if frames:
        out = pd.concat(frames, ignore_index=True)[["date", "series", "value"]]
        (RAW / "fred").mkdir(parents=True, exist_ok=True)
        out.to_csv(RAW / "fred" / "fred_long.csv", index=False)
        pd.Series(FRED_SERIES, name="description").rename_axis("series").to_csv(
            RAW / "fred" / "fred_catalog.csv")
        rng = out.dropna().groupby("series")["date"].agg(["min", "max"])
        print(f"  FRED: {len(frames)} series\n" + rng.to_string())
    return errors


def download_etf() -> list[str]:
    try:
        import yfinance as yf
    except ImportError:
        return ["etf: yfinance not installed (pip install yfinance)"]
    def fetch(tickers: list[str]) -> pd.DataFrame:
        # threads=False: yfinance's parallel mode can hit "database is locked" in its cache
        px = yf.download(tickers, start="2007-01-01", auto_adjust=False, progress=False,
                         group_by="column", threads=False)

        def melt(field: str, name: str) -> pd.DataFrame:
            wide = px[field].copy()
            if isinstance(wide, pd.Series):  # single ticker
                wide = wide.to_frame(tickers[0])
            wide.index.name = "date"
            return wide.reset_index().melt(id_vars="date", var_name="ticker", value_name=name)

        out = melt("Close", "close").merge(melt("Adj Close", "adj_close"), on=["date", "ticker"])
        return out.dropna(subset=["close"])

    try:
        long = fetch(list(ETF_TICKERS))
        for t in sorted(set(ETF_TICKERS) - set(long["ticker"])):  # one retry each
            time.sleep(2)
            long = pd.concat([long, fetch([t])], ignore_index=True)
        long = long.sort_values(["ticker", "date"])
        (RAW / "etf").mkdir(parents=True, exist_ok=True)
        long.to_csv(RAW / "etf" / "etf_prices_long.csv", index=False)
        print(f"  ETF: {long['ticker'].nunique()} tickers, {len(long):,} rows")
        missing = sorted(set(ETF_TICKERS) - set(long["ticker"]))
        return [f"etf {t}: no data" for t in missing]
    except Exception as exc:
        return [f"etf: {exc}"]


SOURCES = {"nyfed": download_nyfed, "fed": download_fed,
           "fred": download_fred, "etf": download_etf}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=list(SOURCES), default=list(SOURCES))
    ap.add_argument("--refresh", action="store_true",
                    help="NY Fed: re-download all series instead of only missing ones")
    args = ap.parse_args(argv)

    errors: list[str] = []
    for name in args.only:
        print(f"[{name}]")
        try:
            errors += (SOURCES[name](refresh=args.refresh) if name == "nyfed"
                       else SOURCES[name]())
        except Exception as exc:
            errors.append(f"{name}: {exc}")

    stamp = {"downloaded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "sources": args.only, "errors": errors}
    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / "download_log.json").write_text(json.dumps(stamp, indent=2))

    print("\nDone." if not errors else f"\nDone with {len(errors)} problem(s):")
    for e in errors:
        print("  -", e)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
