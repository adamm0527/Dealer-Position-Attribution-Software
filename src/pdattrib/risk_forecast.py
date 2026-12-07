"""Weekly Value-at-Risk and Expected Shortfall forecasts for the Treasury book, and backtests.

Forecast for the week t -> t+1, using only information available at t:
    P&L = expected part + market part
    expected part  = net carry of the week (carry + roll-down + inflation accrual - financing),
                     known at t: it depends only on today's curve, today's repo rate and the
                     (lagged) CPI.
    market part    = -sum_k KR_k dz_k - sum_k KRr_k dzr_k + 1/2 Gamma (mean dz)^2
                     with today's key-rate DV01s (KR, nominal; KRr, real), convexity Gamma,
                     and a scenario of key-rate moves dz (bp).

Three ways to generate the scenarios dz:
    HS   historical simulation: the moves of the last W weeks, as they happened
    FHS  filtered historical simulation: each past move rescaled per tenor by
         sigma_today / sigma_then (EWMA volatilities), so the forecast follows the current
         volatility regime
    N    parametric normal: P&L ~ N(expected, KR' Sigma KR) with an EWMA covariance Sigma

VaR_a  = loss exceeded with probability 1-a;  ES_a = average loss beyond VaR_a.

Backtests (realised P&L = the model's full-revaluation weekly P&L of the start-of-week book):
    Kupiec (1995) proportion-of-failures test: exception rate = 1-a?
    Christoffersen (1998) independence test: do exceptions cluster?
    Basel traffic light at 99%: exceptions in the last 250 weeks, green 0-4, amber 5-9, red 10+
    Acerbi-Szekely (2014) Z2 statistic for ES: about 0 if ES is right, > 0 if too low
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .pricing import KEY_TENORS_NOMINAL, KEY_TENORS_REAL

WINDOW = 104          # weeks of history (2 years)
LAMBDA = 0.94         # EWMA decay (RiskMetrics); weekly data -> half-life about 11 weeks
LEVELS = (0.99, 0.975)
NOM = [f"{k:g}" for k in KEY_TENORS_NOMINAL]
REAL = [f"{k:g}" for k in KEY_TENORS_REAL]


# --------------------------------------------------------------------------- inputs
def weekly_exposures(pnl: pd.DataFrame, risk: pd.DataFrame) -> pd.DataFrame:
    """Treasury book per week: key-rate DV01s, convexity, expected (net carry) and realised P&L."""
    ust = risk[risk["asset_class"] == "UST"]
    nom = ust[ust["curve"] == "nominal"].groupby("asof")[[f"kr01_{k}" for k in NOM]].sum()
    real = ust[ust["curve"] == "real"].groupby("asof")[[f"kr01_{k}" for k in REAL]].sum()
    real.columns = [f"rkr01_{k}" for k in REAL]
    gamma = ust.groupby("asof")["convexity_bp2"].sum().rename("gamma")
    p = pnl[pnl["asset_class"] == "UST"]
    w = p.groupby("asof").agg(carry=("carry", "sum"), rolldown=("rolldown", "sum"),
                              inflation=("inflation", "sum"), financing=("financing", "sum"),
                              realised=("total", "sum"))
    w["expected"] = w[["carry", "rolldown", "inflation", "financing"]].sum(axis=1)
    out = w[["expected", "realised"]].join([nom, real, gamma], how="left").fillna(0.0)
    return out


def ewma_vol(x: pd.DataFrame, lam: float = LAMBDA) -> pd.DataFrame:
    """EWMA volatility known at the START of each week (uses moves up to the week before)."""
    var = (x ** 2).ewm(alpha=1 - lam, adjust=False).mean()
    return np.sqrt(var.shift(1))


def ewma_cov(x: np.ndarray, lam: float = LAMBDA) -> np.ndarray:
    """EWMA covariance from rows of x (oldest first), weights lam^(n-1-i)."""
    n = len(x)
    w = lam ** np.arange(n - 1, -1, -1)
    w = w / w.sum()
    return (x * w[:, None]).T @ x


# --------------------------------------------------------------------------- forecasts
def _pnl_from_moves(row, dzn: np.ndarray, dzr: np.ndarray) -> np.ndarray:
    kr = row[[f"kr01_{k}" for k in NOM]].to_numpy(float)
    rkr = row[[f"rkr01_{k}" for k in REAL]].to_numpy(float)
    par = dzn.mean(axis=1)
    return -(dzn @ kr) - (dzr @ rkr) + 0.5 * row["gamma"] * par ** 2


def var_es_from_sample(pnl: np.ndarray, level: float) -> tuple[float, float]:
    """VaR and ES (as positive losses) from a sample of P&L outcomes."""
    losses = -np.asarray(pnl)
    var = np.quantile(losses, level)
    tail = losses[losses >= var]
    return float(var), float(tail.mean())


def forecast(expo: pd.DataFrame, moves: pd.DataFrame, window: int = WINDOW) -> pd.DataFrame:
    """VaR/ES forecasts for every week with a full history window."""
    mv = moves.set_index("asof").sort_index()
    dzn_all = mv[[f"dz_n_{k}" for k in NOM]]
    dzr_all = mv[[f"dz_r_{k}" for k in REAL]]
    vol_n, vol_r = ewma_vol(dzn_all), ewma_vol(dzr_all)
    rows = []
    for i, d in enumerate(mv.index):
        if d not in expo.index or i < window:
            continue
        hist = slice(i - window, i)                        # the weeks before d only
        dzn, dzr = dzn_all.iloc[hist].to_numpy(), dzr_all.iloc[hist].to_numpy()
        row = expo.loc[d]
        mu = row["expected"]
        out = {"asof": d, "expected": mu, "realised": row["realised"],
               "dv01": row[[f"kr01_{k}" for k in NOM]].sum()}

        # HS
        sims = mu + _pnl_from_moves(row, dzn, dzr)
        # FHS: rescale each past move to today's volatility, tenor by tenor
        with np.errstate(divide="ignore", invalid="ignore"):
            sn = vol_n.iloc[i].to_numpy() / vol_n.iloc[hist].to_numpy()
            sr = vol_r.iloc[i].to_numpy() / vol_r.iloc[hist].to_numpy()
        sn, sr = np.nan_to_num(sn, nan=1.0, posinf=1.0), np.nan_to_num(sr, nan=1.0, posinf=1.0)
        sims_f = mu + _pnl_from_moves(row, dzn * sn, dzr * sr)
        # Parametric normal with EWMA covariance of all key-rate moves
        x = np.hstack([dzn, dzr])
        cov = ewma_cov(x)
        expo_vec = np.concatenate([row[[f"kr01_{k}" for k in NOM]].to_numpy(float),
                                   row[[f"rkr01_{k}" for k in REAL]].to_numpy(float)])
        sd = float(np.sqrt(expo_vec @ cov @ expo_vec))

        for a in LEVELS:
            tag = str(a).replace("0.", "")
            v, e = var_es_from_sample(sims, a)
            out[f"var_hs_{tag}"], out[f"es_hs_{tag}"] = v, e
            v, e = var_es_from_sample(sims_f, a)
            out[f"var_fhs_{tag}"], out[f"es_fhs_{tag}"] = v, e
            z = stats.norm.ppf(a)
            out[f"var_n_{tag}"] = -mu + z * sd
            out[f"es_n_{tag}"] = -mu + sd * stats.norm.pdf(z) / (1 - a)
        out["sd_n"] = sd
        rows.append(out)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- backtests
def kupiec(n_exc: int, n: int, p: float) -> tuple[float, float]:
    """Kupiec POF likelihood-ratio statistic and p-value (chi-square, 1 dof)."""
    x, phat = n_exc, n_exc / n
    def ll(q):
        q = min(max(q, 1e-12), 1 - 1e-12)
        return (n - x) * np.log(1 - q) + x * np.log(q)
    lr = -2 * (ll(p) - ll(phat))
    return float(lr), float(1 - stats.chi2.cdf(lr, 1))


def christoffersen(exc: np.ndarray) -> tuple[float, float]:
    """Christoffersen independence LR statistic and p-value (chi-square, 1 dof)."""
    e = exc.astype(int)
    a, b = e[:-1], e[1:]
    n00, n01 = int(((a == 0) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    n10, n11 = int(((a == 1) & (b == 0)).sum()), int(((a == 1) & (b == 1)).sum())
    def ll(q, k0, k1):
        q = min(max(q, 1e-12), 1 - 1e-12)
        return k0 * np.log(1 - q) + k1 * np.log(q)
    p01 = n01 / max(n00 + n01, 1)
    p11 = n11 / max(n10 + n11, 1)
    p = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    lr = -2 * (ll(p, n00 + n10, n01 + n11) - ll(p01, n00, n01) - ll(p11, n10, n11))
    return float(lr), float(1 - stats.chi2.cdf(lr, 1))


def traffic_light(exc99: pd.Series, window: int = 250) -> pd.Series:
    """Basel zone from the number of 99% exceptions in the trailing `window` weeks."""
    count = exc99.astype(int).rolling(window).sum()
    return pd.cut(count, [-1, 4, 9, np.inf], labels=["green", "amber", "red"])


def acerbi_z2(realised: np.ndarray, var: np.ndarray, es: np.ndarray, alpha: float) -> float:
    """Acerbi-Szekely Z2 = sum(L_t * 1[L_t > VaR_t] / ES_t) / (T * (1 - alpha)) - 1,
    with L the realised loss. Expected value 0 when ES is correct; positive = ES too low."""
    loss = -realised
    hit = loss > var
    return float((loss * hit / es).sum() / (len(loss) * (1 - alpha)) - 1)


def backtest(fc: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method in ("hs", "fhs", "n"):
        for a in LEVELS:
            tag = str(a).replace("0.", "")
            var, es = fc[f"var_{method}_{tag}"].to_numpy(), fc[f"es_{method}_{tag}"].to_numpy()
            realised = fc["realised"].to_numpy()
            exc = -realised > var
            n, x = len(exc), int(exc.sum())
            lr_uc, p_uc = kupiec(x, n, 1 - a)
            lr_ind, p_ind = christoffersen(exc)
            row = {"method": {"hs": "Historical simulation", "fhs": "Filtered HS (EWMA)",
                              "n": "Parametric normal (EWMA)"}[method],
                   "level": a, "weeks": n, "exceptions": x, "expected": n * (1 - a),
                   "rate": x / n, "kupiec_p": p_uc, "christoffersen_p": p_ind,
                   "cc_p": float(1 - stats.chi2.cdf(lr_uc + lr_ind, 2)),
                   "avg_var": var.mean()}
            if a == 0.975:
                row["es_z2"] = acerbi_z2(realised, var, es, a)
                row["avg_es"] = es.mean()
            if a == 0.99:
                zones = traffic_light(pd.Series(exc)).dropna()
                row.update({f"weeks_{z}": float((zones == z).mean()) for z in
                            ("green", "amber", "red")})
                row["exceptions_last_250"] = int(exc[-250:].sum())
            rows.append(row)
    return pd.DataFrame(rows)
