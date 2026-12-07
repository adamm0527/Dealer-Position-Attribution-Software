"""Zero-coupon yield curves.

Conventions: maturities m in years; rates as decimals, continuously compounded,
so the discount factor is  D(m) = exp(-z(m) * m).

Nominal curve
    m >= 1y : Svensson function with the Fed's (GSW) published daily parameters.
    m <  1y : linear interpolation between Treasury bill yields (1M, 3M, 6M) converted
              to continuous compounding, joined to the Svensson value at 1y.
              (The GSW fit excludes bills, so it should not be extrapolated below 1y.)
Real (TIPS) curve
    2y <= m <= 20y : Svensson function with the GSW TIPS parameters.
    m < 2y         : flat at the 2y real yield (no reliable short TIPS curve).
    m > 20y        : the 20y real zero plus the 20y->30y slope of FRED TIPS par yields.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PARAMS = ["BETA0", "BETA1", "BETA2", "BETA3", "TAU1", "TAU2"]


def svensson(m, b0, b1, b2, b3, t1, t2):
    """Svensson (1994) zero yield at maturity m, in the units of the betas.

    y(m) = b0
         + b1 * (1 - e^{-m/t1}) / (m/t1)
         + b2 * [(1 - e^{-m/t1}) / (m/t1) - e^{-m/t1}]
         + b3 * [(1 - e^{-m/t2}) / (m/t2) - e^{-m/t2}]

    b0 is the long-run level, b1 the short-end slope, b2 and b3 two humps (curvature)
    located around t1 and t2 years. Pre-1980 GSW rows have b3 = 0 (Nelson-Siegel), and
    a missing TAU2 is then harmless.
    """
    m = np.asarray(m, dtype=float)
    x1 = m / t1
    f1 = (1 - np.exp(-x1)) / x1
    y = b0 + b1 * f1 + b2 * (f1 - np.exp(-x1))
    # Svensson term; zero where b3 = 0 or TAU2 is missing (Nelson-Siegel rows)
    b3 = np.asarray(b3, dtype=float)
    t2 = np.where(np.isfinite(t2), t2, 1.0)
    x2 = m / t2
    f2 = (1 - np.exp(-x2)) / x2
    return y + np.where(b3 != 0, b3 * (f2 - np.exp(-x2)), 0.0)


def bill_bey_to_cc(y_pct: float, m: float) -> float:
    """Convert a Treasury constant-maturity yield (bond-equivalent, percent) to a
    continuously compounded decimal rate. Up to 6 months the bond-equivalent yield is a
    simple-interest rate; beyond that it is compounded semi-annually."""
    y = y_pct / 100.0
    if m <= 0.5:
        return np.log1p(y * m) / m
    return 2.0 * np.log1p(y / 2.0)


@dataclass
class NominalCurve:
    params: dict          # GSW Svensson parameters (betas in percent)
    short: dict           # {maturity_years: cc decimal rate} for bills, m < 1

    def zero(self, m):
        m = np.atleast_1d(np.asarray(m, dtype=float))
        out = np.empty_like(m)
        long = m >= 1.0
        p = self.params
        out[long] = svensson(m[long], p["BETA0"], p["BETA1"], p["BETA2"], p["BETA3"],
                             p["TAU1"], p["TAU2"]) / 100.0
        if (~long).any():
            z1 = svensson(1.0, p["BETA0"], p["BETA1"], p["BETA2"], p["BETA3"],
                          p["TAU1"], p["TAU2"]) / 100.0
            knots = sorted((k, v) for k, v in self.short.items() if np.isfinite(v))
            xs = [k for k, _ in knots] + [1.0]
            ys = [v for _, v in knots] + [float(z1)]
            out[~long] = np.interp(m[~long], xs, ys)  # flat below the shortest knot
        return out

    def discount(self, m):
        m = np.atleast_1d(np.asarray(m, dtype=float))
        return np.exp(-self.zero(m) * m)


@dataclass
class RealCurve:
    params: dict          # GSW TIPS Svensson parameters (betas in percent)
    slope_20_30: float    # decimal per year, from FRED DFII30 - DFII20 (par yields)

    def zero(self, m):
        m = np.atleast_1d(np.asarray(m, dtype=float))
        mm = np.clip(m, 2.0, 20.0)
        p = self.params
        z = svensson(mm, p["BETA0"], p["BETA1"], p["BETA2"], p["BETA3"],
                     p["TAU1"], p["TAU2"]) / 100.0
        beyond = m > 20.0
        z[beyond] = z[beyond] + self.slope_20_30 * (np.minimum(m[beyond], 30.0) - 20.0)
        return z

    def discount(self, m):
        m = np.atleast_1d(np.asarray(m, dtype=float))
        return np.exp(-self.zero(m) * m)
