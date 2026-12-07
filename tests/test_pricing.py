"""Tests of the bond maths and the attribution identity. Run: python -m unittest discover tests"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pdattrib.attribution import bucket_week, reference_cpi  # noqa: E402
from pdattrib.curves import NominalCurve, RealCurve  # noqa: E402
from pdattrib.pricing import (BP, KEY_TENORS_NOMINAL, Bonds, coupon_schedule,  # noqa: E402
                              discount, explain_move, hat_weights, ladder_maturities,
                              risk_measures, value)

P0 = dict(BETA0=4.5, BETA1=-0.5, BETA2=1.0, BETA3=0.5, TAU1=1.5, TAU2=8.0)
P1 = dict(BETA0=4.8, BETA1=-0.6, BETA2=1.2, BETA3=0.3, TAU1=1.5, TAU2=8.0)
SHORT = {1 / 12: 0.041, 0.25: 0.0405, 0.5: 0.040}


class Shifted:
    """A curve shifted in parallel by d (decimal)."""
    def __init__(self, c, d):
        self.c, self.d = c, d

    def zero(self, t):
        return self.c.zero(t) + self.d


class TestPricing(unittest.TestCase):
    def setUp(self):
        self.c = NominalCurve(P0, SHORT)

    def test_ladder_and_schedule(self):
        np.testing.assert_allclose(ladder_maturities(3, 6, 0.25), np.arange(3.25, 6.01, 0.25))
        T = coupon_schedule(np.array([1.25]))
        np.testing.assert_allclose(T[0], [1.25, 0.75, 0.25])

    def test_par_ladder_prices_at_par_and_matches_mv(self):
        mats = ladder_maturities(2, 10, 0.25)
        b = Bonds.par_ladder(mats, self.c, 1000.0)
        unit = (b.CF * np.where(b.mask, discount(self.c, b.T), 0)).sum(axis=1)
        np.testing.assert_allclose(unit, 1.0, atol=1e-12)
        self.assertAlmostEqual(value(b, self.c).sum(), 1000.0, places=8)

    def test_hat_weights_sum_to_one(self):
        W = hat_weights(np.linspace(0, 40, 101), KEY_TENORS_NOMINAL)
        np.testing.assert_allclose(W.sum(axis=-1), 1.0)

    def test_key_rate_dv01s_match_bump_and_reprice(self):
        b = Bonds.par_ladder(ladder_maturities(7, 11, 0.25), self.c, 100.0)
        rm = risk_measures(b, self.c, KEY_TENORS_NOMINAL)
        up = value(b, Shifted(self.c, 0.5 * BP)).sum()
        dn = value(b, Shifted(self.c, -0.5 * BP)).sum()
        self.assertAlmostEqual(rm["dv01"], dn - up, places=8)  # central difference

    def test_second_order_explains_parallel_move(self):
        b = Bonds.par_ladder(ladder_maturities(11, 30, 0.25), self.c, 100.0)
        d, dt = 0.005, 7 / 365.25
        full = value(b, Shifted(self.c, d), dt).sum() - value(b, self.c, dt).sum()
        first, second = explain_move(b, self.c, np.full(len(KEY_TENORS_NOMINAL), d),
                                     KEY_TENORS_NOMINAL, dt)
        err1 = abs(full - first.sum())            # first order only
        err2 = abs(full - first.sum() - second)   # with convexity: third order remains
        self.assertLess(err2, 0.1 * err1)         # convexity removes > 90% of the error
        self.assertLess(err2, 0.005 * abs(full))  # what is left is < 0.5% of the move


class TestAttribution(unittest.TestCase):
    def test_components_add_up_to_full_revaluation(self):
        c0, c1 = NominalCurve(P0, SHORT), NominalCurve(P1, SHORT)
        r = RealCurve(dict(P0, BETA0=2.0), 0.0)
        days, mv = 7, 5000.0
        dt = days / 365.25
        res, _ = bucket_week("coupon", 3, 6, mv, (c0, r), (c1, r), dt, days,
                             r_fin=0.04, r_bill=0.04)
        b = Bonds.par_ladder(ladder_maturities(3, 6, 0.25), c0, mv)
        v1 = value(b, c1, dt).sum()
        explained = res["carry"] + res["rolldown"] + res["market_full"]
        self.assertAlmostEqual(explained, v1 - mv, places=8)
        kr = sum(v for k, v in res.items() if k.startswith("kr_"))
        self.assertAlmostEqual(kr + res["convexity"] + res["residual"], res["market_full"],
                               places=8)
        self.assertAlmostEqual(res["financing"], -mv * 0.04 * 7 / 360, places=10)

    def test_reference_cpi_follows_treasury_rule(self):
        cpi = pd.Series([300.0, 303.0], index=pd.to_datetime(["2026-07-01", "2026-08-01"]))
        d = pd.DatetimeIndex(["2026-10-01", "2026-10-16"])
        ref = reference_cpi(cpi, d)
        self.assertAlmostEqual(ref.iloc[0], 300.0)                   # day 1 = CPI of M-3
        self.assertAlmostEqual(ref.iloc[1], 300.0 + 15 / 31 * 3.0)  # linear within month


if __name__ == "__main__":
    unittest.main()
