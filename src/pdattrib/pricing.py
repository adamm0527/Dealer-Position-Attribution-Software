"""Bond maths on a zero curve: representative ladders, prices, key-rate sensitivities.

Notation
    T    cash-flow times in years (2-D array: bonds x cash flows, zero-padded)
    CF   cash-flow amounts per 1 unit of face (same shape)
    z(T) continuously compounded zero rate, D(T) = exp(-z(T) T)
    P    = sum_i CF_i D(T_i)                       (dirty price per unit face)

Sensitivities to a change dz(T) of the zero curve, expanded to second order:
    dP ~ -sum_i CF_i D(T_i) T_i dz(T_i)  +  1/2 sum_i CF_i D(T_i) T_i^2 dz(T_i)^2

Key rates: the curve change is described by its moves dz_k at a few key tenors K and linearly
interpolated in between (flat outside), i.e. dz(T) = sum_k w_k(T) dz_k with "hat" weights w_k
that sum to 1. The key-rate DV01 for tenor k is then
    KR01_k = sum_i CF_i D(T_i) T_i w_k(T_i) * 1bp,
and the key-rate DV01s add up to the parallel DV01.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

KEY_TENORS_NOMINAL = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30], dtype=float)
KEY_TENORS_REAL = np.array([2, 3, 5, 7, 10, 20, 30], dtype=float)
BP = 1e-4


def ladder_maturities(lo: float, hi: float, step: float) -> np.ndarray:
    """Maturities lo+step, lo+2*step, ..., hi (the bucket range is (lo, hi])."""
    n = int(round((hi - lo) / step))
    return lo + step * np.arange(1, n + 1)


def coupon_schedule(maturities: np.ndarray, freq: int = 2) -> np.ndarray:
    """Cash-flow times for bonds paying `freq` coupons a year, counted back from maturity.
    Returns a (bonds x max_cf) array, zero-padded (0 = no cash flow)."""
    period = 1.0 / freq
    n_cf = np.ceil(maturities / period - 1e-9).astype(int)
    T = np.zeros((len(maturities), n_cf.max()))
    for j, (m, n) in enumerate(zip(maturities, n_cf)):
        T[j, :n] = m - period * np.arange(n)
    return T


def hat_weights(tau: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """Linear-interpolation weights of each key tenor at times tau. Shape tau.shape + (K,)."""
    eye = np.eye(len(keys))
    flat = tau.reshape(-1)
    W = np.stack([np.interp(flat, keys, eye[k]) for k in range(len(keys))], axis=-1)
    return W.reshape(tau.shape + (len(keys),))


@dataclass
class Bonds:
    """A set of bonds sharing one curve. Times and flows per unit face; `face` per bond."""
    T: np.ndarray     # (n, m) cash-flow times, 0 where padded
    CF: np.ndarray    # (n, m) cash-flow amounts per unit face
    face: np.ndarray  # (n,)   face amount held (USD mn)

    @property
    def mask(self):
        return self.T > 0

    @classmethod
    def par_ladder(cls, maturities, curve, mv_total: float, coupon: bool = True, freq: int = 2):
        """Bonds priced at par on `curve`, splitting `mv_total` evenly across maturities.
        coupon=False gives zero-coupon bonds (bills)."""
        if coupon:
            T = coupon_schedule(maturities, freq)
            D = np.where(T > 0, discount(curve, T), 0.0)
            annuity = D.sum(axis=1) / freq
            c = (1 - discount(curve, maturities)) / annuity          # par coupon rate
            CF = np.where(T > 0, c[:, None] / freq, 0.0)
            CF[np.arange(len(maturities)), 0] += 1.0                 # principal at maturity
        else:
            T = maturities[:, None].astype(float)
            CF = np.ones_like(T)
        price = (CF * np.where(T > 0, discount(curve, T), 0.0)).sum(axis=1)
        face = (mv_total / len(maturities)) / price
        return cls(T=T, CF=CF, face=face)


def discount(curve, T: np.ndarray) -> np.ndarray:
    """Discount factors for an array of times of any shape (times <= 0 give 1)."""
    t = np.maximum(np.asarray(T, dtype=float), 1e-9)
    return np.exp(-curve.zero(t.reshape(-1)).reshape(t.shape) * t)


def value(bonds: Bonds, curve, shift: float = 0.0) -> np.ndarray:
    """Value per bond after `shift` years have passed (cash flows due by then are
    received as cash, the rest discounted on `curve` at their remaining time)."""
    tau = bonds.T - shift
    live = bonds.mask & (tau > 1e-12)
    paid = bonds.mask & ~live
    pv = np.where(live, bonds.CF * discount(curve, np.where(live, tau, 1.0)), 0.0)
    cash = np.where(paid, bonds.CF, 0.0)
    return bonds.face * (pv + cash).sum(axis=1)


def sensitivities(bonds: Bonds, curve, keys: np.ndarray, shift: float = 0.0):
    """Analytic key-rate exposures at time `shift`:
    returns (G, C) with G[k] = sum CF D tau w_k (USD per unit dz) and the cash-flow-level
    arrays needed for second order. G[k] * 1bp is the key-rate DV01."""
    tau = bonds.T - shift
    live = bonds.mask & (tau > 1e-12)
    tau_ = np.where(live, tau, 0.0)
    pv = np.where(live, bonds.CF * discount(curve, np.where(live, tau, 1.0)), 0.0)
    pv = pv * bonds.face[:, None]
    W = hat_weights(tau_, keys)                                       # (n, m, K)
    G = np.einsum("nm,nm,nmk->k", pv, tau_, W)
    return G, pv, tau_, W


def explain_move(bonds: Bonds, curve0, dz_keys: np.ndarray, keys: np.ndarray, shift: float):
    """Risk-based estimate of the value change from a curve move dz_keys (at key tenors),
    taken after time `shift` has passed on the old curve.
    Returns (per-key first-order P&L array, second-order P&L)."""
    G, pv, tau, W = sensitivities(bonds, curve0, keys, shift)
    first_by_key = -G * dz_keys
    dz = W @ dz_keys                                                  # (n, m)
    second = 0.5 * (pv * tau ** 2 * dz ** 2).sum()
    return first_by_key, second


def risk_measures(bonds: Bonds, curve, keys: np.ndarray) -> dict:
    """Start-of-week risk: key-rate DV01s (USD mn per bp, positive = loses when rates rise),
    total DV01, and convexity (USD mn per bp^2)."""
    G, pv, tau, _ = sensitivities(bonds, curve, keys, 0.0)
    kr01 = G * BP
    conv = (pv * tau ** 2).sum() * BP ** 2
    return {"kr01": kr01, "dv01": kr01.sum(), "convexity_bp2": conv,
            "mv": value(bonds, curve, 0.0).sum()}
