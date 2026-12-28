# Structured Products Pricing

Pricing and hedging of equity structured products in Python, built from scratch with NumPy and SciPy.

The project follows the work of a **structurer**: **price** a product, understand **what drives its coupon**, **hedge** an option, **measure the P&L** of the hedge and **compare the model with the market**. The logic is tested independently of the code it checks.

## Highlights

- Black-Scholes prices and analytical Greeks, validated against finite differences.
- Monte Carlo pricing on simulated GBM paths, with standard errors and confidence intervals.
- Delta-hedging simulator: discrete rebalancing, wrong volatility, transaction costs.
- Reverse convertible and autocall pricing, with a fair coupon solver.
- Real market data: Euro Stoxx 50 volatility, and a real autocall compared with its issuer's estimate.

## 1. Structured products

### Products

Nominal `N = 100`, investor's point of view.

- **Reverse convertible**: a bond minus a put. A coupon is always paid; the capital is at risk if the final price is below the strike `K = k * S0`.
- **Autocall**: at each yearly date, if the stock is above the call barrier `b * S0`, the note is redeemed with all coupons accrued so far. If it is never called, the nominal is repaid if the final price is above the protection barrier `p * S0`; otherwise the investor bears the fall of the stock from `S0`, possibly reduced by a buffer.

The **fair coupon** `c*` is the coupon for which the product is worth exactly `N` at issue. It has a closed formula for the reverse convertible (checked by Monte Carlo) and is found by bisection for the autocall.

### Base case

`S0 = 100`, `T = 3` years, `r = 5%`, `sigma = 20%`, no dividend, `b = 100%`, `p = 70%`, 200,000 paths.

| Product | Total fair coupon | Per year | Probability of capital loss | Expected life (years) |
|---|---|---|---|---|
| Reverse convertible, k = 100% | 24.31% | 8.10% | 39.8% | 3.00 |
| Reverse convertible, k = 70% | 17.59% | 5.86% | 9.9% | 3.00 |
| Autocall, p = 70% | depends on call date | 11.82% | 8.3% | 1.75 |

The autocall rate is higher but **conditional**: it is paid only if the note is called (about 76% of paths). With a similar 70% threshold, its losses are also much deeper: below it, repayment drops to `N * S_T / S0`, whereas the reverse convertible declines progressively from `N`.

![Autocall call dates](docs/autocall_call_dates.png)

### What drives the fair coupon?

![Fair coupon sensitivities](docs/autocall_sensitivities.png)

- **Volatility**: the investor sells downside protection, which is worth more when volatility is high.
- **Call barrier**: a higher barrier makes an early call less likely.
- **Protection barrier**: a higher barrier means less protection.

A higher coupon is always paid for, with more risk or a lower chance of receiving it.

Over 20 independent seeds, the autocall fair coupon averages 11.74% with a standard deviation of 0.04 percentage points (the table uses one seed).

## 2. Delta-hedging

A seller sells a European call and hedges it in delta at discrete dates. **What is left at maturity, and why?**

Setup: `S0 = K = 100`, `T = 1`, `r = 5%`, `sigma = 20%`, premium 10.45.

**The hedging error shrinks as we rebalance more often.**

| Rebalancing dates | 4 | 12 | 52 | 252 |
|---|---|---|---|---|
| Std of discounted P&L | 3.06 | 1.84 | 0.91 | 0.41 |

![P&L distribution](docs/hedge_pnl_distribution.png)

**It decays like 1/√n** (fitted log-log slope: -0.485, theory: -0.5).

![Std vs rebalancing frequency](docs/hedge_std_loglog.png)

**A wrong volatility has a first-order effect.** The mean P&L matches `C(sigma_implied) - C(sigma_real)`: a 5-point volatility gap moves it by almost 2.

![P&L vs real volatility](docs/P%26L_VS_real_vol.png)

**Rebalancing is not free.** With a 0.1% proportional cost, the average cost exceeds the standard deviation of the replication error beyond roughly 200 to 250 dates. This crossing is not an optimal frequency, which depends on risk aversion and cost level.

![Risk vs cost trade-off](docs/tradeoff.png)

## 3. Foundations

Black-Scholes with continuous dividend yield, Greeks, and European Monte Carlo converging to the closed formula.

![Monte Carlo convergence](docs/mc_convergence.png)

## 4. Real market data

**Volatility is far from constant.** On the Euro Stoxx 50 (2008-2026), the one-year volatility ranges from 10% to 42%.

![Rolling volatility](docs/stoxx50_rolling_vol.png)

**A real product.** A 5-year Barclays autocall (August 2026) is priced at **94.13%** of nominal by this model, against an issuer estimate of **97.28%**. Assumptions were fixed beforehand. No single parameter closes the 3-point gap within the tested ranges; the model has no volatility surface, and dividends and funding spread are assumptions. See notebook 04.

## Repository layout

```
├── src/
│   ├── black_scholes.py     prices and Greeks
│   ├── monte_carlo.py       Monte Carlo pricers
│   ├── paths.py             GBM path simulation (exact scheme)
│   ├── hedging.py           delta-hedging P&L simulator
│   ├── products.py          product payoffs and fair coupon solver
│   └── market_data.py       price loading and rolling volatility
├── scripts/                 market data download
├── tests/                   pytest tests for each module
├── notebooks/
│   ├── 01_black_scholes_greeks_mc.ipynb
│   ├── 02_delta_hedging.ipynb
│   ├── 03_pricing.ipynb
│   └── 04_real_data.ipynb
└── docs/                    figures
```

## Installation

```bash
git clone https://github.com/DamienLedoux/Structured-Products-Pricing.git
cd Structured-Products-Pricing
conda create -n structu python=3.11
conda activate structu
conda install numpy scipy pandas matplotlib pytest jupyter
pip install yfinance
python scripts/download_data.py   # needed for notebook 04
pytest -v
```

## Usage example

Run from a script or notebook with `src/` on the Python path.

```python
from paths import simulate_gbm_paths
from monte_carlo import mc_price
from products import autocall_payoff, bisect_fair_coupon

# One time step per observation date
S = simulate_gbm_paths(S0=100, T=3.0, mu=0.05, sigma=0.20,
                       n_steps=3, n_paths=200_000, seed=42)

def price(c):
    X, theta = autocall_payoff(S, N=100, b=1.0, p=0.7, c=c, T=3.0)
    value, _, _ = mc_price(X, T=theta, r=0.05)
    return value

bisect_fair_coupon(price, target=100, c_low=0.0, c_high=1.0)   # about 0.118
```

## Validation

181 tests, designed to be independent of the code they check:

- put-call parity and finite-difference Greeks;
- Monte Carlo against Black-Scholes, within 3 standard errors;
- cross-checks between the autocall and the reverse convertible, and exact barrier cases;
- the coupon solver tested on functions with known roots;
- rolling volatility tested on a series with a known result.

The tests were challenged by **deliberately breaking the code** to make sure that the expected test fails.

## Limits of the model

- **Constant volatility**, with no smile or skew, and no jumps.
- **No issuer credit risk** in the structured product examples, and no margin or fees.
- **Constant rate**, and no dividends in the structured product examples.
- **Not calibrated on an implied volatility surface**: volatility is assumed or historical.
- **Risk-neutral probabilities** are pricing tools, not forecasts.
- **Simplified transaction costs** in the hedging simulator.

## Author

Damien Ledoux