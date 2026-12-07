"""Report figures (run after run_attribution.py and run_indicators.py).

    python scripts/make_figures.py            -> reports/figures/*.png

Every figure has a CSV with the same numbers in data/results/ (the table view).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from pdattrib.paths import DATA, PROCESSED  # noqa: E402

RESULTS = DATA / "results"
FIGS = ROOT / "reports" / "figures"

# Palette (validated categorical order, chrome and diverging poles)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
POS, NEG, MID = "#2a78d6", "#e34948", "#f0efec"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "font.size": 10, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 12, "axes.titleweight": "semibold", "axes.titlelocation": "left",
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False,
    "lines.linewidth": 2, "lines.solid_capstyle": "round", "figure.dpi": 150,
})

BN = FuncFormatter(lambda v, _: f"{v / 1000:,.0f}")


def subtitle(ax, text):
    ax.text(0, 1.02, text, transform=ax.transAxes, color=INK2, fontsize=9, va="bottom")


def save(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIGS / name)


def components(pnl):
    w = pnl.groupby("asof_end")[["carry", "rolldown", "inflation", "financing", "rates",
                                 "convexity", "residual", "total"]].sum()
    w["net_carry"] = w[["carry", "rolldown", "inflation", "financing"]].sum(axis=1)
    w["market"] = w[["rates", "convexity", "residual"]].sum(axis=1)
    return w


# --------------------------------------------------------------------------- figures
def fig_cumulative(pnl):
    w = components(pnl).cumsum()
    fig, ax = plt.subplots(figsize=(9, 4.6))
    lines = [("Total", "total", SERIES[0]), ("Market moves", "market", SERIES[1]),
             ("Net carry", "net_carry", SERIES[2])]
    for label, col, c in lines:
        ax.plot(w.index, w[col], color=c, label=label)
        ax.plot(w.index[-1], w[col].iloc[-1], "o", color=c, ms=6, mec=SURFACE, mew=2)
        ax.annotate(f"{label} {w[col].iloc[-1] / 1000:,.0f}", (w.index[-1], w[col].iloc[-1]),
                    xytext=(8, 0), textcoords="offset points", va="center", color=INK2,
                    fontsize=9)
    ax.axhline(0, color=AXIS, lw=1)
    ax.yaxis.set_major_formatter(BN)
    ax.set_ylabel("USD bn")
    ax.set_xlim(w.index[0], w.index[-1] + pd.Timedelta(days=420))
    ax.set_xticks(pd.to_datetime([f"{y}-01-01" for y in range(2014, 2027, 2)]),
                  [str(y) for y in range(2014, 2027, 2)])
    ax.legend(loc="lower left", ncol=3)
    ax.set_title("Cumulative modelled P&L of the dealers' Treasury cash book", pad=22)
    subtitle(ax, "Weekly, Apr 2013 – Oct 2026. Net carry = carry + roll-down + inflation − financing;"
                 " market moves = rates + convexity + residual")
    save(fig, "fig1_cumulative_pnl.png")


def fig_yearly(pnl):
    w = components(pnl)
    w["other"] = w["convexity"] + w["residual"]
    y = w.groupby(w.index.year)[["carry", "rolldown", "inflation", "financing", "rates",
                                 "other", "total"]].sum()
    parts = [("Carry", "carry"), ("Roll-down", "rolldown"), ("Inflation accrual", "inflation"),
             ("Financing", "financing"), ("Rates", "rates"), ("Convexity + residual", "other")]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(y))
    pos_base, neg_base = np.zeros(len(y)), np.zeros(len(y))
    for (label, col), c in zip(parts, SERIES):
        v = y[col].to_numpy()
        base = np.where(v >= 0, pos_base, neg_base)
        ax.bar(x, v, bottom=base, width=0.62, color=c, label=label, edgecolor=SURFACE, lw=1)
        pos_base += np.where(v >= 0, v, 0)
        neg_base += np.where(v < 0, v, 0)
    ax.plot(x, y["total"], "o", color=INK, ms=6, mec=SURFACE, mew=2, label="Total", zorder=5)
    ax.axhline(0, color=AXIS, lw=1)
    labels = [str(i) for i in y.index]
    labels[-1] += "\nYTD"
    ax.set_xticks(x, labels)
    ax.grid(axis="x", visible=False)
    ax.yaxis.set_major_formatter(BN)
    ax.set_ylabel("USD bn")
    ax.legend(ncol=4, loc="lower left", fontsize=8.5)
    ax.set_title("Where the Treasury book's P&L came from, by year", pad=22)
    subtitle(ax, "Gains stack above zero, losses below; the dot is the year's total")
    save(fig, "fig2_yearly_by_factor.png")


def fig_waterfall(pnl, year=2022):
    p = pnl[pnl["asof_end"].dt.year == year]
    kr = {c: p[c].sum() for c in p if c.startswith(("kr_", "rkr_"))}
    groups = {
        "Rates: ≤ 1y": [k for k in kr if k.startswith("kr_") and float(k[3:]) <= 1],
        "Rates: 2–5y": [k for k in kr if k.startswith("kr_") and 2 <= float(k[3:]) <= 5],
        "Rates: 7–10y": [k for k in kr if k.startswith("kr_") and 7 <= float(k[3:]) <= 10],
        "Rates: 20–30y": [k for k in kr if k.startswith("kr_") and float(k[3:]) >= 20],
        "Real rates (TIPS)": [k for k in kr if k.startswith("rkr_")],
    }
    steps = [("Carry", p["carry"].sum()), ("Roll-down", p["rolldown"].sum()),
             ("Inflation accrual", p["inflation"].sum()), ("Financing", p["financing"].sum())]
    steps += [(g, sum(kr[k] for k in ks)) for g, ks in groups.items()]
    steps += [("Convexity", p["convexity"].sum()), ("Residual", p["residual"].sum())]
    total = p["total"].sum()
    fig, ax = plt.subplots(figsize=(9, 4.8))
    run = 0.0
    for i, (label, v) in enumerate(steps):
        ax.bar(i, v, bottom=run, width=0.6, color=POS if v >= 0 else NEG)
        ax.text(i, run + v + (300 if v >= 0 else -300), f"{v / 1000:+.1f}".replace("-0.0", "0.0"),
                ha="center", va="bottom" if v >= 0 else "top", fontsize=8.5, color=INK2)
        if i < len(steps) - 1:
            ax.plot([i + 0.3, i + 0.7], [run + v] * 2, color=AXIS, lw=1)
        run += v
    ax.bar(len(steps), total, width=0.6, color=INK2)
    ax.text(len(steps), total - 300, f"{total / 1000:+.1f}", ha="center", va="top",
            fontsize=9, color=INK, weight="semibold")
    ax.axhline(0, color=AXIS, lw=1)
    levels = np.cumsum([0] + [v for _, v in steps])
    lo, hi = min(levels.min(), total), max(levels.max(), 0)
    pad = 0.12 * (hi - lo)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xticks(range(len(steps) + 1), [s[0] for s in steps] + ["Total"], rotation=35,
                  ha="right")
    ax.grid(axis="x", visible=False)
    ax.yaxis.set_major_formatter(BN)
    ax.set_ylabel("USD bn")
    ax.set_title(f"P&L walk for {year}: from carry to the total", pad=22)
    subtitle(ax, "Blue adds to P&L, red subtracts; labels in USD bn")
    save(fig, f"fig3_waterfall_{year}.png")


def fig_kr_heatmap(risk):
    nom = risk[risk["curve"] == "nominal"]
    kr = [c for c in nom if c.startswith("kr01_") and nom[c].notna().any()]
    m = nom.groupby("asof")[kr].sum().resample("ME").mean()
    tenors = [c[5:] for c in kr]
    cmap = LinearSegmentedColormap.from_list("div", [NEG, MID, POS])
    lim = np.nanpercentile(np.abs(m.to_numpy()), 99)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    im = ax.imshow(m.T.to_numpy(), aspect="auto", cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim),
                   extent=[0, len(m), len(tenors) - 0.5, -0.5], interpolation="nearest")
    years = [i for i, d in enumerate(m.index) if d.month == 1]
    ax.set_xticks(years, [m.index[i].year for i in years])
    ax.set_yticks(range(len(tenors)), [f"{t}y" for t in tenors])
    ax.invert_yaxis()
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, pad=0.01)
    cb.set_label("USD mn per bp", color=INK2)
    cb.outline.set_visible(False)
    ax.set_ylabel("Key tenor")
    ax.set_title("Where along the curve the book's rate risk sits", pad=22)
    subtitle(ax, "Key-rate DV01 of the nominal Treasury book, monthly average. "
                 "Blue = long (loses if rates rise), red = short")
    save(fig, "fig4_keyrate_dv01_heatmap.png")


def fig_shares(ind):
    """P&L (USD bn) and risk share (%) per bucket, on harmonised buckets so that every bucket
    covers the full period and the risk shares add up to 100%."""
    b = ind[(ind["level"] == "bucket_harmonised") & (ind["sub_class"] != "FRN")].copy()
    b["name"] = [s if s == k else f"{s} {k}" for s, k in zip(b["sub_class"],
                                                             b["bucket_harmonised"])]
    b = b.sort_values("risk_share")
    y = np.arange(len(b))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 5), sharey=True,
                                 gridspec_kw={"wspace": 0.08})
    v = b["pnl_total"] / 1000
    a1.barh(y, v, height=0.6, color=[POS if x >= 0 else NEG for x in v])
    for yi, x in zip(y, v):
        a1.text(x + (0.4 if x >= 0 else -0.4), yi, f"{x:+.1f}", va="center",
                ha="left" if x >= 0 else "right", fontsize=8.5, color=INK2)
    a1.axvline(0, color=AXIS, lw=1)
    a1.set_xlim(v.min() * 1.35 if v.min() < 0 else -1, max(v.max(), 0) * 1.35 + 1)
    a1.set_yticks(y, b["name"])
    a1.grid(axis="y", visible=False)
    a1.set_xlabel("Total modelled P&L, USD bn")
    r = 100 * b["risk_share"]
    a2.barh(y, r, height=0.6, color=SERIES[1])
    for yi, x in zip(y, r):
        a2.text(x + 1, yi, f"{x:.0f}%", va="center", fontsize=8.5, color=INK2)
    a2.axvline(0, color=AXIS, lw=1)
    a2.set_xlim(min(r.min(), 0) - 2, r.max() * 1.18)
    a2.grid(axis="y", visible=False)
    a2.set_xlabel("Share of P&L risk (variance), %")
    a1.set_title("Who made (or lost) the money, and who carried the risk", pad=22)
    subtitle(a1, "Treasury book by bucket, Apr 2013 – Oct 2026. Risk share = Euler "
                 "contribution to weekly P&L variance; shares add up to 100%")
    save(fig, "fig5_pnl_vs_risk_share.png")


def fig_etf(pnl, etf, keyid="PDPOSGSC-G21", ticker="TLT"):
    p = pnl[pnl["keyid"] == keyid].copy()
    p["model"] = p[["carry", "rolldown", "inflation", "market_full"]].sum(axis=1) / p["mv"]
    e = etf[etf["ticker"] == ticker].rename(columns={"asof": "asof_end"})
    m = p.merge(e, on="asof_end")
    x, yv = 100 * m["model"], 100 * m["ret"]
    fig, ax = plt.subplots(figsize=(5.4, 5))
    ax.plot(x, yv, "o", color=SERIES[0], ms=5, alpha=0.7, mec=SURFACE, mew=1)
    lim = max(x.abs().max(), yv.abs().max()) * 1.05
    ax.plot([-lim, lim], [-lim, lim], color=AXIS, lw=1)
    ax.text(-lim * 0.5, -lim * 0.8, "45° line: model = market", ha="left", color=MUTED,
            fontsize=8.5)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("Modelled weekly return of the 21y+ bucket, %")
    ax.set_ylabel(f"{ticker} ETF weekly total return, %")
    ax.set_title("Model vs market: 21y+ Treasuries", pad=22)
    subtitle(ax, f"{len(m)} weeks since Jan 2022; correlation {x.corr(yv):.3f}")
    save(fig, "fig6_model_vs_etf_21y.png")


def fig_var_backtest(fc, bt):
    """Weekly realised P&L against the 99% VaR forecasts; exceptions marked."""
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    d = fc["asof"]
    ax.bar(d, fc["realised"], width=5, color=AXIS, label="Realised weekly P&L")
    ax.plot(d, -fc["var_hs_99"], color=SERIES[1], lw=1.6, label="−VaR 99%, historical simulation")
    ax.plot(d, -fc["var_fhs_99"], color=SERIES[0], lw=1.6, label="−VaR 99%, filtered HS (EWMA)")
    exc = fc["realised"] < -fc["var_fhs_99"]
    ax.plot(d[exc], fc.loc[exc, "realised"], "o", color=NEG, ms=6, mec=SURFACE, mew=1.5,
            label="Loss beyond filtered-HS VaR")
    ax.axhline(0, color=AXIS, lw=1)
    ax.yaxis.set_major_formatter(BN)
    ax.set_ylabel("USD bn")
    ax.legend(loc="lower left", fontsize=8.5, ncol=2)
    hs = bt[(bt["method"] == "Historical simulation") & (bt["level"] == 0.99)].iloc[0]
    fh = bt[(bt["method"] == "Filtered HS (EWMA)") & (bt["level"] == 0.99)].iloc[0]
    ax.set_title("Forecast vs realised: weekly 99% VaR of the Treasury book", pad=22)
    subtitle(ax, f"{len(fc)} weeks, Apr 2015 – Oct 2026. Exceptions: historical simulation "
                 f"{int(hs['exceptions'])}, filtered HS {int(fh['exceptions'])} "
                 f"(expected {hs['expected']:.0f})")
    save(fig, "fig7_var_backtest.png")


def fig_stress(st):
    """Full-revaluation P&L of the latest book under each scenario."""
    order = list(dict.fromkeys(st["scenario"]))
    t = st.groupby("scenario")[["pnl_full", "pnl_first_order"]].sum().reindex(order) / 1000
    kinds = st.drop_duplicates("scenario").set_index("scenario")["type"].reindex(order)
    fig, ax = plt.subplots(figsize=(9, 5.4))
    y = np.arange(len(t))[::-1]
    ax.barh(y, t["pnl_full"], height=0.62,
            color=[POS if v >= 0 else NEG for v in t["pnl_full"]])
    ax.plot(t["pnl_first_order"], y, "|", color=INK, ms=14, mew=2,
            label="Duration-only (first-order) estimate")
    for yi, v, f in zip(y, t["pnl_full"], t["pnl_first_order"]):
        edge = max(v, f) + 1.5 if v >= 0 else min(v, f) - 1.5   # clear of bar and tick
        ax.text(edge, yi, f"{v:+.1f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=8.5, color=INK2)
    labels = [f"{n}" + ("  (hist.)" if k == "historical" else "") for n, k in kinds.items()]
    ax.set_yticks(y, labels)
    ax.axvline(0, color=AXIS, lw=1)
    lim = t.abs().to_numpy().max() * 1.25
    ax.set_xlim(-lim, lim * 0.75)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("P&L of the book of " + f"{st['asof'].iloc[0]:%d %b %Y}" + ", USD bn")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.set_title("Stress test: what past shocks and stylised moves would do today", pad=22)
    subtitle(ax, "Full revaluation of Treasuries, TIPS and corporates. Historical episodes "
                 "before Oct 2023 shock rates only (no spread data)")
    save(fig, "fig8_stress_scenarios.png")


def fig_corporates(pnl):
    p = pnl[pnl["asset_class"] == "Corporate"]
    w = p.groupby("asof_end")[["carry", "rolldown", "financing", "rates", "spread",
                               "convexity", "residual", "total"]].sum()
    w["net_carry"] = w[["carry", "rolldown", "financing"]].sum(axis=1)
    w["other"] = w["convexity"] + w["residual"]
    c = w.cumsum()
    fig, ax = plt.subplots(figsize=(9, 4.4))
    lines = [("Total", "total", SERIES[0]), ("Treasury rates", "rates", SERIES[1]),
             ("Credit spreads", "spread", SERIES[2]), ("Net carry", "net_carry", SERIES[3])]
    for label, col, colr in lines:
        ax.plot(c.index, c[col], color=colr, label=f"{label} ({c[col].iloc[-1] / 1000:+.2f})")
    ax.axhline(0, color=AXIS, lw=1)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:,.1f}"))
    ax.set_ylabel("USD bn")
    ax.set_xlim(c.index[0], c.index[-1] + pd.Timedelta(days=20))
    ax.legend(loc="upper left", ncol=2, fontsize=8.5)
    ax.set_title("Corporate bond book: cumulative modelled P&L by source", pad=22)
    subtitle(ax, "Investment grade and high yield, Oct 2023 – Oct 2026 (spread data limit); "
                 "totals in USD bn in the legend")
    save(fig, "fig9_corporates.png")


def main():
    pnl_all = pd.read_csv(RESULTS / "pnl_bucket_weekly.csv", parse_dates=["asof", "asof_end"])
    risk_all = pd.read_csv(RESULTS / "risk_bucket_weekly.csv", parse_dates=["asof"])
    ind = pd.read_csv(RESULTS / "indicators_full_period.csv")
    pnl = pnl_all[pnl_all["asset_class"] == "UST"]            # figures 1-6: Treasury book
    risk = risk_all[risk_all["asset_class"] == "UST"]
    ind = ind[ind["asset_class"] == "UST"]
    etf = pd.read_csv(PROCESSED / "etf_weekly.csv", parse_dates=["asof"])
    fig_cumulative(pnl)
    fig_yearly(pnl)
    fig_waterfall(pnl, 2022)
    fig_kr_heatmap(risk)
    fig_shares(ind)
    fig_etf(pnl, etf)
    fc = pd.read_csv(RESULTS / "var_forecasts_weekly.csv", parse_dates=["asof"])
    bt = pd.read_csv(RESULTS / "var_backtest.csv")
    st = pd.read_csv(RESULTS / "stress_scenarios.csv", parse_dates=["asof"])
    fig_var_backtest(fc, bt)
    fig_stress(st)
    fig_corporates(pnl_all)


if __name__ == "__main__":
    main()
