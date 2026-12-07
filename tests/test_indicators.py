"""Tests of the performance indicators on small synthetic books."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pdattrib.indicators import indicator_table, max_drawdown, weekly_node_series  # noqa: E402
from pdattrib.pricing import KEY_TENORS_NOMINAL  # noqa: E402


def synthetic_book(n_weeks=60, seed=0):
    """Two nominal buckets with random exposures and curve moves."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n_weeks + 1, freq="W-WED")
    moves = pd.DataFrame({"asof": dates[:-1], "asof_end": dates[1:]})
    for k in KEY_TENORS_NOMINAL:
        moves[f"dz_n_{k:g}"] = rng.normal(0, 5, n_weeks)
    for k in (2, 3, 5, 7, 10, 20, 30):
        moves[f"dz_r_{k:g}"] = 0.0
    pnl_rows, risk_rows = [], []
    for kid, scale in (("A", 1.0), ("B", 3.0)):
        for i, (d0, d1) in enumerate(zip(dates[:-1], dates[1:])):
            kr = rng.uniform(0, 2, len(KEY_TENORS_NOMINAL)) * scale
            dz = moves.loc[i, [f"dz_n_{k:g}" for k in KEY_TENORS_NOMINAL]].to_numpy(float)
            rates = -(kr * dz).sum()
            carry = rng.normal(1, 0.1)
            pnl_rows.append({"asof": d0, "asof_end": d1, "keyid": kid, "sub_class": "Coupons",
                             "bucket": kid, "mv": 1000 * scale, "carry": carry, "rolldown": 0,
                             "inflation": 0, "financing": -0.5, "rates": rates,
                             "convexity": 0, "residual": 0, "dv01": kr.sum(),
                             "total": rates + carry - 0.5})
            risk_rows.append({"asof": d0, "keyid": kid, "curve": "nominal",
                              **{f"kr01_{k:g}": v for k, v in zip(KEY_TENORS_NOMINAL, kr)}})
    return pd.DataFrame(pnl_rows), pd.DataFrame(risk_rows), moves


class TestIndicators(unittest.TestCase):
    def setUp(self):
        self.pnl, self.risk, self.moves = synthetic_book()

    def test_max_drawdown(self):
        self.assertEqual(max_drawdown(pd.Series([0, 5, 2, 7, 1, 3])), 6)

    def test_static_plus_timing_equals_first_order_rates(self):
        w = weekly_node_series(self.pnl, self.risk, self.moves, {})
        np.testing.assert_allclose(w["rates_static"] + w["rates_timing"], w["rates"],
                                   atol=1e-9)

    def test_timing_is_zero_for_constant_exposure(self):
        r = self.risk.copy()
        kr = [c for c in r if c.startswith("kr01_")]
        r[kr] = 1.0
        w = weekly_node_series(self.pnl, r, self.moves, {"keyid": "A"})
        np.testing.assert_allclose(w["rates_timing"], 0.0, atol=1e-9)

    def test_shares_add_up_across_a_partition(self):
        t = indicator_table(self.pnl, self.risk, self.moves, ["bucket"])
        self.assertAlmostEqual(t["pnl_share"].sum(), 1.0, places=10)
        self.assertAlmostEqual(t["risk_share"].sum(), 1.0, places=10)

    def test_sharpe_and_hit_ratio_definitions(self):
        t = indicator_table(self.pnl, self.risk, self.moves, []).iloc[0]
        weekly = self.pnl.groupby("asof")["total"].sum()
        self.assertAlmostEqual(t["sharpe"], weekly.mean() / weekly.std() * np.sqrt(365.25 / 7))
        self.assertAlmostEqual(t["hit_ratio"], (weekly > 0).mean())


if __name__ == "__main__":
    unittest.main()
