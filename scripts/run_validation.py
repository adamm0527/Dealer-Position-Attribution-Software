"""Validate the attribution results (run after run_attribution.py). From the project root:

    python scripts/run_validation.py
"""
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from pdattrib.paths import DATA, PROCESSED  # noqa: E402
from pdattrib.validation import etf_comparison, run_pla  # noqa: E402

RESULTS = DATA / "results"


def main():
    warnings.filterwarnings("ignore", message="ks_2samp")
    pnl = pd.read_csv(RESULTS / "pnl_bucket_weekly.csv", parse_dates=["asof", "asof_end"])
    etf = pd.read_csv(PROCESSED / "etf_weekly.csv", parse_dates=["asof"])

    pla = pd.concat([run_pla(pnl.assign(level="Treasury book"), ["level"]),
                     run_pla(pnl.assign(level="sub-class"), ["level", "sub_class"]),
                     run_pla(pnl.assign(level="bucket"), ["level", "sub_class", "bucket"])])
    pla.to_csv(RESULTS / "validation_pla.csv", index=False)
    cmp_ = etf_comparison(pnl, etf)
    cmp_.to_csv(RESULTS / "validation_etf.csv", index=False)

    pd.set_option("display.width", 200)
    print("FRTB P&L attribution test (full revaluation vs risk-based, weekly market move):")
    print(pla.round(4).to_string(index=False))
    print("\nModelled bucket returns vs ETF total returns:")
    print(cmp_.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
