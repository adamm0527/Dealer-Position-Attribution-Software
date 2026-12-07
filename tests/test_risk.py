"""Tests of corporates, risk forecasts/backtests and stress scenarios."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pdattrib.corporates import (IG_SPREAD_KNOTS, SpreadCurve,  # noqa: E402
                                 corporate_bucket_week)
from pdattrib.curves import NominalCurve  # noqa: E402
from pdattrib.pricing import Bonds, ladder_maturities, value  # noqa: E402
from pdattrib.risk_forecast import (acerbi_z2, christoffersen, kupiec,  # noqa: E402
                                    traffic_light, var_es_from_sample)
from pdattrib.stress import Shifted, _first_order  # noqa: E402

P0 = dict(BETA0=4.5, BETA1=-0.5, BETA2=1.0, BETA3=0.5, TAU1=1.5, TAU2=8.0)
P1 = dict(BETA0=4.7, BETA1=-0.4, BETA2=1.1, BETA3=0.4, TAU1=1.5, TAU2=8.0)
SHORT = {1 / 12: 0.041, 0.25: 0.0405, 0.5: 0.040}


class TestCorporates(unittest.TestCase):
    def test_components_add_up(self):
        n0, n1 = NominalCurve(P0, SHORT), NominalCurve(P1, SHORT)
        s0 = SpreadCurve(n0, IG_SPREAD_KNOTS, np.full(6, 0.010))
        s1 = SpreadCurve(n1, IG_SPREAD_KNOTS, np.full(6, 0.012))
        dt = 7 / 365.25
        res, risk = corporate_bucket_week(5, 10, 1000.0, n0, n1, s0, s1, dt, 7, 0.04)
        kr = sum(v for k, v in res.items() if k.startswith("kr_"))
        self.assertAlmostEqual(kr + res["spread"] + res["convexity"] + res["residual"],
                               res["market_full"], places=8)
        self.assertLess(res["spread"], 0)            # wider spreads hurt a long position
        self.assertGreater(risk["cs01"], 0)
        self.assertAlmostEqual(risk["cs01"], risk["dv01"], places=6)  # flat spread shift


class TestBacktests(unittest.TestCase):
    def test_var_es_from_sample(self):
        pnl = -np.arange(1, 101, dtype=float)        # losses 1..100
        var, es = var_es_from_sample(pnl, 0.95)
        self.assertAlmostEqual(var, np.quantile(np.arange(1, 101), 0.95))
        self.assertGreaterEqual(es, var)

    def test_kupiec_zero_when_rate_matches(self):
        lr, p = kupiec(10, 1000, 0.01)
        self.assertAlmostEqual(lr, 0.0, places=10)
        self.assertAlmostEqual(p, 1.0, places=10)

    def test_kupiec_rejects_far_too_many_exceptions(self):
        self.assertLess(kupiec(40, 1000, 0.01)[1], 0.001)

    def test_christoffersen_detects_clustering(self):
        exc = np.zeros(500, dtype=bool)
        exc[100:110] = True                           # ten exceptions in a row
        self.assertLess(christoffersen(exc)[1], 0.001)

    def test_traffic_light_zones(self):
        exc = pd.Series([False] * 240 + [True] * 10)
        self.assertEqual(traffic_light(exc).iloc[-1], "red")

    def test_acerbi_z2_zero_for_exact_es(self):
        # every loss beyond VaR equals ES, and exceptions occur at exactly the target rate
        n, a = 1000, 0.975
        realised = np.zeros(n)
        realised[:25] = -2.0
        z2 = acerbi_z2(realised, var=np.ones(n), es=np.full(n, 2.0), alpha=a)
        self.assertAlmostEqual(z2, 0.0, places=10)


class TestStress(unittest.TestCase):
    def setUp(self):
        self.c = NominalCurve(P0, SHORT)
        self.b = Bonds.par_ladder(ladder_maturities(7, 11, 0.25), self.c, 1000.0)

    def test_zero_shock_zero_pnl(self):
        zero = Shifted(self.c, lambda m: np.zeros(np.shape(m)))
        self.assertAlmostEqual(value(self.b, zero).sum() - 1000.0, 0.0, places=8)

    def test_convexity_makes_full_reval_beat_duration_both_ways(self):
        for bp in (100, -100):
            f = (lambda m, bp=bp: np.full(np.shape(m), bp * 1e-4))
            full = value(self.b, Shifted(self.c, f)).sum() - 1000.0
            first = _first_order(self.b, self.c, f)
            self.assertGreater(full, first)          # long position: convexity helps


if __name__ == "__main__":
    unittest.main()
