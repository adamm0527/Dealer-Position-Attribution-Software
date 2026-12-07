"""Data-layer tests. Run from the project root:

    python -m unittest discover tests        (or: pytest)

The tests on processed data are skipped until `python -m pdattrib.build` has run.
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pdattrib import loaders  # noqa: E402
from pdattrib.curves import NominalCurve, RealCurve, bill_bey_to_cc, svensson  # noqa: E402
from pdattrib.paths import PROCESSED, RAW  # noqa: E402

HAVE_RAW = (RAW / "fed" / "gsw_nominal.csv").exists()
HAVE_PROCESSED = (PROCESSED / "reconciliation.csv").exists()


class TestHierarchy(unittest.TestCase):
    def setUp(self):
        self.h = loaders.load_hierarchy()

    def test_keyids_unique(self):
        self.assertFalse(self.h["keyid"].duplicated().any())

    def test_every_leaf_points_to_a_reported_total(self):
        totals = set(self.h.loc[self.h["role"] == "total", "keyid"])
        leaves = self.h[self.h["role"] == "leaf"]
        self.assertTrue(leaves["total_keyid"].isin(totals).all())

    def test_maturity_bounds_ordered(self):
        b = self.h.dropna(subset=["mat_lo_y", "mat_hi_y"])
        self.assertTrue((b["mat_lo_y"] < b["mat_hi_y"]).all())


class TestCurveMaths(unittest.TestCase):
    def test_svensson_long_end_tends_to_beta0(self):
        self.assertAlmostEqual(float(svensson(1e4, 4.0, -1.0, 2.0, 1.0, 2.0, 10.0)), 4.0,
                               places=2)

    def test_svensson_short_end_tends_to_beta0_plus_beta1(self):
        self.assertAlmostEqual(float(svensson(1e-6, 4.0, -1.0, 2.0, 1.0, 2.0, 10.0)), 3.0,
                               places=4)

    def test_bill_conversion(self):
        # 5% simple interest over 3 months -> ln(1.0125)/0.25
        self.assertAlmostEqual(bill_bey_to_cc(5.0, 0.25), np.log(1.0125) / 0.25, places=12)

    def test_nominal_curve_joins_at_one_year(self):
        p = dict(BETA0=4.0, BETA1=-1.0, BETA2=2.0, BETA3=1.0, TAU1=2.0, TAU2=10.0)
        c = NominalCurve(p, {1 / 12: 0.050, 0.25: 0.049, 0.5: 0.048})
        self.assertAlmostEqual(c.zero(0.999999)[0], c.zero(1.0)[0], places=6)
        df = c.discount(np.linspace(0.01, 30, 200))
        self.assertTrue((np.diff(df) < 0).all())  # positive rates: discount factors fall

    def test_real_curve_extension_beyond_20y(self):
        p = dict(BETA0=2.0, BETA1=0.0, BETA2=0.0, BETA3=0.0, TAU1=1.0, TAU2=1.0)
        c = RealCurve(p, slope_20_30=0.0005)
        self.assertAlmostEqual(c.zero(30.0)[0] - c.zero(20.0)[0], 0.005, places=10)
        self.assertAlmostEqual(c.zero(0.5)[0], c.zero(2.0)[0], places=12)  # flat < 2y


@unittest.skipUnless(HAVE_RAW, "raw data not downloaded")
class TestRawData(unittest.TestCase):
    def test_svensson_reproduces_published_fed_yields(self):
        g = loaders.load_gsw_nominal().loc["2013-04-01":].dropna(subset=["BETA0"])
        for m in (1, 2, 5, 10, 20, 30):
            fit = svensson(m, g.BETA0, g.BETA1, g.BETA2, g.BETA3, g.TAU1, g.TAU2)
            # published yields are rounded to 4 decimals (percent)
            self.assertLess(np.nanmax(np.abs(fit - g[f"SVENY{m:02d}"])), 1e-3)

    def test_positions_are_wednesdays(self):
        p = loaders.load_pd_long()
        p = p[p["keyid"].str.startswith("PDPOS")]
        self.assertTrue((p["asof"].dt.dayofweek == 2).all())


@unittest.skipUnless(HAVE_PROCESSED, "run `python -m pdattrib.build` first")
class TestProcessed(unittest.TestCase):
    def test_totals_reconcile_since_2022(self):
        r = pd.read_csv(PROCESSED / "reconciliation.csv", parse_dates=["asof"])
        r = r[r["asof"] >= "2022-01-05"]
        self.assertLessEqual(r["diff"].abs().max(), 10)  # USD mn; rounding only

    def test_every_week_has_a_curve(self):
        m = pd.read_csv(PROCESSED / "market_weekly.csv", parse_dates=["asof", "nom_mkt_date"])
        self.assertFalse(m[["nom_BETA0", "real_BETA0"]].isna().any().any())
        self.assertLessEqual((m["asof"] - m["nom_mkt_date"]).dt.days.max(), 3)


if __name__ == "__main__":
    unittest.main()
