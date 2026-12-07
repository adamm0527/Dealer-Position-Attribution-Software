# Methodology outline

*Attribution of modelled economic performance based on publicly observable dealer positions and
market movements.* Mizser Ádám Zoltán, BME project laboratory (BMEVITMM379). Draft, October 2026.

## 1. Objective

Estimate the weekly economic P&L of the aggregate primary-dealer fixed-income book from public data.
Then decompose it along two axes:

- **Product hierarchy:** total → asset class → sub-class → maturity bucket.
- **Risk factors:** carry and roll-down, interest-rate curve moves, credit spread moves, convexity
  and an unexplained residual.

Finally, validate the method on history and state its limits. The result is a *model* of P&L. Dealers'
actual P&L is not published, so validation tests the model's internal accuracy and its consistency
with observable market returns, not its match to reported profits.

## 2. Data

| Source | Content | Use |
|---|---|---|
| NY Fed Primary Dealer Statistics (FR 2004A) | Weekly net positions (long − short) at market value, USD mn, as of Wednesday; Apr 2013 – now | Exposures |
| Fed staff yield curves (Gürkaynak–Sack–Wright) | Daily Svensson parameters for nominal Treasuries (1961–) and TIPS real yields (1999–) | Pricing and curve moves |
| FRED | Treasury bill yields, TIPS par yields, SOFR / fed funds, CPI, ICE BofA corporate spreads by maturity (last 3 years only), Moody's yields, mortgage rates | Short end, financing, credit, MBS |
| Yahoo Finance | Bond ETF total returns by maturity (SHY, IEI, IEF, TLH, TLT, TIP, LQD, IGSB/IGIB/IGLB, HYG, MBB, AGZ, …) | Validation only |

**Product hierarchy** (`data/reference/hierarchy.csv`) maps the 48 FR 2004 position series to
asset class / sub-class / maturity bucket, with the bucket's maturity range and an in-scope flag.

**Series breaks.** The reporting form changed in Jan 2015, Jan 2022 and Jul 2024. Retired codes are
kept and mapped onto the same hierarchy:

- Treasury coupons > 11y split into 11–21y and > 21y in 2022.
- Agency pass-throughs split into TBAs and specified pools in 2022.
- Corporate IG > 13 months and HY were split by maturity in 2015.

A *harmonised bucket* column gives a consistent history across the breaks.

**Data quality.** Every week, each reported total is reconciled with the sum of its buckets. Since 2022
all six totals match exactly (USD 1mn rounding). One finding: the Treasury total, labelled
"excluding TIPS", actually includes TIPS.

**Scope** (in build order): Treasury bills, coupons, FRNs → TIPS → corporates (IG, HY) → agency debt →
agency MBS. Munis, ABS, non-agency MBS and commercial paper are excluded (no usable free market data).
The in-scope classes cover about 96% of gross dealer positions (Oct 2026).

## 3. Yield curves

Rates are continuously compounded decimals; the discount factor is $D(m)=e^{-z(m)\,m}$.

**Nominal curve.** For $m \ge 1$ year, the Svensson (1994) function with the Fed's daily parameters:

$$
z(m)=\beta_0+\beta_1\frac{1-e^{-m/\tau_1}}{m/\tau_1}
+\beta_2\left[\frac{1-e^{-m/\tau_1}}{m/\tau_1}-e^{-m/\tau_1}\right]
+\beta_3\left[\frac{1-e^{-m/\tau_2}}{m/\tau_2}-e^{-m/\tau_2}\right]
$$

$\beta_0$ is the long-run level, $\beta_0+\beta_1$ the instantaneous short rate, and $\beta_2,\beta_3$ add
humps near $\tau_1,\tau_2$. Our implementation reproduces the Fed's published zero yields to within
0.04 bp on every day since 2013.

The Fed fit excludes bills, so below 1 year we interpolate 1M/3M/6M bill yields, converted to
continuous compounding, up to the Svensson 1-year value.

**Real (TIPS) curve.** The GSW TIPS Svensson curve on 2–20y:

- Below 2y it is held flat.
- Beyond 20y it is extended with the slope of the 20y→30y TIPS par yields.

Recent fitted parameters are extreme (e.g. $\beta_0\approx 0$), so the curves are never extrapolated
outside their published ranges.

**Credit spreads.** ICE BofA option-adjusted spreads by maturity bucket (IG 1–3, 3–5, 5–7, 7–10,
10–15, 15y+) and the HY index spread. Available from Oct 2023, which sets the start of corporate
attribution.

## 4. From positions to exposures

The dealer data gives only the market value $MV_b$ of each bucket $b$. Each bucket becomes a
*representative portfolio*:

1. **Maturity ladder.** Spread $MV_b$ evenly across bonds maturing quarterly within the bucket's range
   (e.g. 3–6y → 3.25, 3.5, …, 6y). Planned enrichment: weight the ladder by Treasury debt outstanding
   by maturity (Monthly Statement of the Public Debt) instead of evenly.
2. **Coupons.** Each bond pays a semi-annual par coupon, i.e. it is priced at par on the curve of the
   day it enters the book. This is a neutral assumption about the unobserved coupons.
3. **Notional.** Each bond's face amount is set so that the bonds' market values add up to $MV_b$.

For a bond with cash flows $c_i$ at times $t_i$, $P=\sum_i c_i D(t_i)$. The risk measures are:

- **PV01 / DV01:** $-\partial P/\partial z$ for a 1bp parallel shift, from full revaluation (bump and
  reprice).
- **Key-rate DV01s** $KR_k$ at tenors $k\in\{0.25,1,2,3,5,7,10,20,30\}$: bump the zero curve by 1bp
  with a triangular weight peaking at $k$. The key-rate DV01s add up to the parallel DV01.
- **Convexity** $\Gamma=\partial^2P/\partial z^2$.
- **CS01** for corporates: sensitivity to a 1bp change in the bucket's credit spread, which is added
  to the Treasury zero curve.

Instrument-specific treatment:

| Instrument | Treatment |
|---|---|
| Bills | Zero-coupon bonds on the nominal curve. |
| FRNs | Coupon resets weekly, so rate risk ≈ 0. P&L = carry (floating coupon minus financing); discount-margin risk is ignored. |
| TIPS | Priced on the real curve. Inflation accrual (index-ratio change, from lagged CPI) is carry. |
| Corporates | Treasury curve + bucket OAS. IG by maturity bucket; HY uses the index spread. |
| Agency debt | Nominal curve. The agency–Treasury spread goes to the residual (no free data). |
| Agency MBS | Empirical duration, explained below. |

**Agency MBS.** A pass-through's duration moves with rates because of prepayments, and no free
option-adjusted model inputs are available. So the duration is estimated empirically: rolling
regressions of weekly MBS ETF (MBB) returns on changes in Treasury key rates. Two caveats:

- Dealers are long about $450bn of specified pools against a roughly $420bn short in TBAs. A single
  duration nets these almost to zero, so the pool-versus-TBA basis risk is invisible to the model.
  This is reported as a limitation.
- The regression uses MBB data, so validating MBS against MBB must be out of sample.

## 5. Weekly P&L and its attribution

Horizon: Wednesday $t$ to Wednesday $t+1$ ($\Delta t = 7/365$). P&L is earned on the start-of-week
portfolio (positions are only seen on Wednesdays, so intra-week trading is invisible).

**Full-revaluation P&L** (the model's "truth"), per bond:

$$
\text{PnL}^{\text{full}} = P(t{+}1;\,\text{curve}_{t+1}) - P(t;\,\text{curve}_t) + \text{coupon cash}
\;-\; MV_t\, r^{\text{fin}}_t\,\Delta t
$$

The last term is financing. Long positions are funded in repo and shorts earn the repo rate, at SOFR
(effective fed funds before Apr 2018). This makes the P&L *economic*: excess return over funding.

**Decomposition**, by adding and subtracting $P(t{+}1;\text{curve}_t)$:

$$
\underbrace{P(t{+}1;\text{curve}_t)-P(t;\text{curve}_t)+\text{coupon}-\text{financing}}_{\text{carry and roll-down}}
\;+\;
\underbrace{P(t{+}1;\text{curve}_{t+1})-P(t{+}1;\text{curve}_t)}_{\text{market move}}
$$

The market move is explained by the sensitivities ("risk-based P&L explain"):

$$
\text{market move} \approx -\sum_k KR_k\,\Delta z_k \;+\; \tfrac12\,\Gamma\,(\Delta \bar z)^2 \;-\; CS01\,\Delta s
\;+\; \varepsilon
$$

Here $\Delta \bar z$ is the parallel component of the curve move. The residual $\varepsilon$ is what
the sensitivities miss: higher-order terms, interaction effects, and spread moves not covered by the
factors.

**Hierarchical aggregation.** Every term is computed per bond, so it adds up exactly through bond →
bucket → sub-class → asset class → total, for each factor.

**Curve factors.** A PCA on weekly key-rate changes $\Delta z_k$ gives level, slope and curvature
loadings $e_j$ (Litterman–Scheinkman 1991). Rate P&L is re-expressed as
$\sum_j (KR\cdot e_j)\,f_j$, with $f_j$ the factor moves, which gives an intuitive summary (e.g.
"the book lost $X on a bear steepening").

**Implied trading (by-product).** $MV_{t+1}-MV_t-\text{PnL}^{\text{price}}$ estimates net purchases
during the week. It is not P&L, but it is a consistency check against FR 2004B trading volumes.

## 6. Validation

1. **Approximation quality, using the FRTB P&L attribution test** (Basel III market-risk rules, MAR32).
   Risk-based P&L is compared with full-revaluation P&L per bucket and per asset class:
   - Spearman rank correlation (green ≥ 0.80, red < 0.70).
   - Kolmogorov–Smirnov distance between the two distributions (green ≤ 0.09, red > 0.12).

   Because full revaluation and the risk-based estimate share the same curve model, this test
   measures the approximation only, and with ten key tenors it passes easily (first results: every
   Treasury bucket green, Spearman about 0.999). To make it informative it is also run with coarser
   risk factors (parallel DV01 only, three PCA factors) and longer horizons (monthly).
2. **Market consistency.** Modelled weekly bucket returns against ETFs of matching maturity (e.g. 7–11y
   coupons vs IEF, 21y+ vs TLT, TIPS vs TIP/STIP/LTPZ, IG buckets vs IGSB/IGIB/IGLB). Measured by
   correlation, tracking error and beta. ETF expense ratios and index composition differences are
   expected sources of error.
3. **Implied trading** against reported transaction volumes (plausibility of magnitudes).
4. **Stress episodes:** 2013 taper tantrum, March 2020, 2022 hiking cycle, March 2023 regional bank
   stress, April 2025 tariff sell-off. For each: the factor attribution, and whether the residual stays
   small.
5. **Sensitivity to assumptions:** even vs debt-outstanding-weighted ladder, par vs historical coupons,
   SOFR vs fed funds financing.

## 7. Performance indicators

Computed for any node of the hierarchy (book, asset class, sub-class, bucket) and any period (full
sample, calendar year). $\text{PnL}_t$ is the weekly economic P&L (already net of financing, so it is
an excess return), $G_t=|MV_t|$ the gross market value and $DV01_t$ the start-of-week rate risk.

| Indicator | Definition | What it tells |
|---|---|---|
| Return on gross MV | $\sum_t \text{PnL}_t \,/\, \overline{G} \,/\, \text{years}$ | Profitability per dollar of balance sheet |
| Volatility | $\sigma(\text{PnL}_t)\sqrt{52}$ (USD and % of $\overline G$) | Size of the swings |
| Sharpe-type ratio | $\overline{\text{PnL}}/\sigma(\text{PnL})\cdot\sqrt{52}$ | Return per unit of volatility |
| Maximum drawdown | Largest peak-to-trough fall of cumulative P&L | Worst loss run |
| Hit ratio | Share of weeks with $\text{PnL}_t>0$ | Consistency |
| P&L per DV01 | $\sum_t \text{PnL}_t / \overline{DV01}$, in bp | Yield move "earned" per unit of rate risk |
| Carry break-even | $(\text{carry}+\text{roll}+\text{infl.}+\text{fin.})_t / DV01_t$, in bp per week | How far yields can rise before net carry is wiped out |
| P&L contribution | $\sum_t \text{PnL}^{(i)}_t / \sum_t \text{PnL}_t$ | Who made the money |
| Risk contribution | $\text{Cov}(\text{PnL}^{(i)},\text{PnL})/\text{Var}(\text{PnL})$ (Euler allocation, sums to 1) | Who carried the risk |

**Positioning skill (timing).** Split the rates P&L of each node into a *static* part, earned by the
average exposure over the period, and a *timing* part, earned by deviating from it:

$$
-\sum_k KR_{k,t}\,\Delta z_{k,t}
=\underbrace{-\sum_k \overline{KR}_k\,\Delta z_{k,t}}_{\text{static}}
\;\underbrace{-\sum_k (KR_{k,t}-\overline{KR}_k)\,\Delta z_{k,t}}_{\text{timing}}
$$

Exposures are measured at the start of each week, so there is no look-ahead. A positive and
statistically significant timing P&L (t-test on the weekly series) would mean dealers added duration
before rallies and cut it before sell-offs. Market-value effects only move exposure *after* a move,
so they cannot create timing P&L.

## 8. Prediction: risk forecasts and their backtesting

The model's forward-looking outputs are forecasts of the *distribution* of next week's P&L, made with
information available at the start of the week, and then tested against the P&L that followed.

1. **Expected P&L.** If the curve does not move, the model predicts net carry (carry + roll-down +
   inflation − financing). How much of realised P&L this explains is measured by regime.
2. **Value at Risk and Expected Shortfall.** Start-of-week exposures (key-rate DV01s, convexity) are
   applied to curve moves to get a distribution of next week's P&L:
   - *Historical simulation:* the last 2 years of weekly key-rate moves applied to today's exposures.
   - *Filtered historical simulation:* the same moves rescaled by an exponentially weighted (EWMA)
     volatility, so the forecast reacts faster to calmer or stormier markets.
   - *Parametric:* normal distribution with the EWMA covariance of key-rate moves,
     $\sigma^2_{\text{PnL}}=KR^\top\Sigma\,KR$.

   VaR is reported at 99% and 97.5%; Expected Shortfall at 97.5% (the Basel FRTB measure).
   Implementation choices: a 104-week (2-year) window, EWMA decay λ = 0.94, and delta-gamma
   revaluation (key-rate DV01s plus convexity) of each scenario. The forecast is made for the
   Treasury book, which has the long history needed for backtesting (601 weeks, Apr 2015 –
   Oct 2026).
3. **Backtesting.** An *exception* is a week whose loss exceeds the VaR forecast.
   - **Kupiec test:** is the exception rate equal to the target (1% or 2.5%)?
   - **Christoffersen test:** are exceptions independent, or do they cluster?
   - **Basel traffic light:** number of exceptions in the last 250 observations (green 0–4,
     amber 5–9, red 10+ at 99%).
   - **ES backtest:** average loss in exception weeks compared with the ES forecast.

   The three VaR methods are compared on these tests, which validates the methodology out of sample.
4. **Scenarios and stress tests.** Historical shocks (2013 taper tantrum, March 2020, 2022, March 2023,
   April 2025) and hypothetical curve moves (parallel ±100bp, bear steepener, bull flattener) applied
   to the current book with full revaluation: the loss a repeat would cause today.
5. **Nowcast (optional).** Positions are published about a week late. Daily market moves applied to
   the latest published book estimate the current week's P&L before the data appears.

## 9. Visual outputs

- **Report figures** (`scripts/make_figures.py` → `reports/figures/`):
  - cumulative P&L by factor;
  - yearly P&L by factor;
  - waterfall of a chosen period;
  - key-rate DV01 profile over time;
  - P&L share versus risk share by bucket;
  - VaR backtest (weekly P&L against −VaR, exceptions marked);
  - stress-episode panels.
- **Presentation dashboard:** an interactive page to choose a period and drill down through the
  hierarchy (book → sub-class → bucket), showing P&L by factor, the indicators above and the risk
  forecasts.

## 10. Known limitations

- An aggregate of about 25 dealers' books: no dealer-level view.
- Positions are seen weekly, so intra-week trading P&L is invisible.
- Derivative hedges (futures, swaps, options) are not in the cash positions.
- Within-bucket maturities and coupons are assumed.
- MBS: the empirical duration hides pool-versus-TBA basis risk.
- Corporate history is limited to about 3 years by data availability.
- Agency spread and corporate spread differences within a bucket go to the residual.

## 11. Plan

| Week | Deliverable |
|---|---|
| 6 | Data acquired, hierarchy mapped, data model built and reconciled; methodology outline ✔ |
| 6–7 | Pricing and risk engine; Treasury + TIPS attribution 2013–2026; first validation (FRTB test, ETF comparison) ✔ |
| 7 | Status report; performance indicators; first figures ✔ |
| 8–13 | Corporates; VaR/ES forecasts and backtests; stress scenarios; positioning-skill analysis ✔ |
| 13 | Final report |
| 14 | 8-minute presentation |
| Future work | Agency debt and MBS; PCA factor view; dashboard; nowcast; harder FRTB test with coarser factors |
