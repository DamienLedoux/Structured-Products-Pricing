# Structured Products Pricing

Pricing and hedging of structured products in Python.

The project follows the work of a **structurer**: **price** a product, **hedge** it (delta-hedging) and **measure the P&L** of the hedge. All the code is written and tested so that every line can be explained.

## What is done

### Phase 1: foundations

- **Black-Scholes** with continuous dividend yield: call and put prices.
- **Analytical Greeks**: delta, gamma, vega, rho, theta (call and put).
- **European Monte Carlo**: price, standard error and 95% confidence interval, validated against the closed formula.
- **Notebook 01**: Greeks curves, effect of maturity on gamma, Monte Carlo convergence.

![Monte Carlo convergence](docs/mc_convergence.png)

### Phase 2: delta-hedging

- **Path simulation**: geometric Brownian motion with an exact scheme (no discretisation error, whatever the number of steps).
- **Delta-hedging simulator**: a seller sells a call, hedges it in delta at discrete dates, and the function returns the final hedging P&L on every simulated path.
- **Transaction costs** (proportional to the traded notional) and **wrong volatility** (the stock moves with a volatility different from the one used to price and hedge).
- **Notebook 02**: P&L distributions, convergence rate of the hedging error, effect of a wrong volatility, transaction costs, risk-versus-cost trade-off, role of gamma.

#### The question behind phase 2

A structurer sells a call and hedges it in delta. **How much is left at maturity, and why?** In continuous time, with the right volatility, the P&L is zero. In practice it is not, for three reasons: discrete rebalancing, wrong volatility, and transaction costs.

#### Main results

Setup: European call, `S0 = K = 100`, `T = 1`, `r = 5%`, `sigma_impl = 20%`, stock simulated with drift `mu = r`. P&L discounted to date 0 (the premium is 10.45).

**1. The P&L is centred on 0 and its spread shrinks as we rebalance more often.**

| Rebalancing dates | 4 | 12 | 52 | 252 |
|---|---|---|---|---|
| Mean of discounted P&L | -0.03 | 0.00 | 0.00 | 0.00 |
| Std of discounted P&L | 3.06 | 1.84 | 0.91 | 0.41 |

![P&L distribution](docs/hedge_pnl_distribution.png)

**2. The replication error decays like 1/√n.** On a log-log scale the standard deviation of the P&L is a straight line of slope -0.485 (theory: -0.5). It follows the asymptotic formula `sqrt(pi/4) * vega * sigma * sqrt(dt)`, slightly below it for very few dates (the formula is an asymptotic result).

![Std vs rebalancing frequency](docs/hedge_std_loglog.png)

**3. A wrong volatility has a first-order effect.** If the real volatility is `sigma_real` and the seller hedges with `sigma_impl`, the mean discounted P&L matches `C(sigma_impl) - C(sigma_real)`: the seller wins when the option was sold too expensive, and loses otherwise. A 5-point gap in volatility moves the mean P&L by about 1.9, against a standard deviation of 0.4 at daily rebalancing.

![P&L vs real volatility](docs/vol_error.png)

**4. Rebalancing more often is not free.** The average transaction cost grows roughly like √n while the replication error decays like 1/√n. With a cost of 0.1% of the traded notional, the two curves cross at around 200 to 250 rebalancing dates. This crossing is **not** an optimal frequency: the optimum depends on what the structurer minimises (risk aversion) and on the cost level.

![Risk vs cost trade-off](docs/tradeoff.png)

## Repository layout

```
Structured-Products-Pricing/
├── src/
│   ├── black_scholes.py     prices and Greeks
│   ├── monte_carlo.py       European Monte Carlo pricer
│   ├── paths.py             GBM path simulation (exact scheme)
│   └── hedging.py           delta-hedging P&L simulator
├── tests/                   pytest tests for each module
├── notebooks/               exploration and results (import src/)
├── docs/                    figures used in this README
├── pyproject.toml           pytest configuration
└── README.md
```

The logic lives in `src/`. Notebooks only contain calls and plots.

## Installation

```bash
git clone https://github.com/DamienLedoux/Structured-Products-Pricing.git
cd Structured-Products-Pricing
conda create -n structu python=3.11
conda activate structu
conda install numpy scipy pandas matplotlib pytest jupyter
```

Run the tests (from the project root):

```bash
pytest -v
```

## Usage examples

```python
import black_scholes as bs
import monte_carlo as mc
from paths import simulate_gbm_paths
from hedging import delta_hedge_pnl

# Reference case: S = K = 100, T = 1, r = 5%, sigma = 20%, q = 0
bs.bs_call(100, 100, 1.0, 0.05, 0.20)     # 10.4506
bs.bs_delta_call(100, 100, 1.0, 0.05, 0.20)

# Monte Carlo: price, standard error, 95% confidence interval
price, se, (low, high) = mc.mc_european(
    100, 100, 1.0, 0.05, 0.20, option_type="call", n_paths=1_000_000, seed=42
)

# Simulated stock paths: shape (n_paths, n_steps + 1), column 0 = S0
S = simulate_gbm_paths(S0=100, T=1.0, mu=0.05, sigma=0.20,
                       n_steps=252, n_paths=40_000, seed=42)

# Final P&L of a short call hedged in delta at each date, shape (n_paths,)
# (not discounted: multiply by exp(-r*T) to compare with the premium)
pnl = delta_hedge_pnl(S, K=100, T=1.0, r=0.05, sigma_impl=0.20, c=0.0)
```

Conventions: `T` in years, `r` and `q` annualised and continuous, vega for a volatility change of 1.00 and theta per year. In the hedging module, `c` is a proportional cost charged on rebalancing trades only (no cost on the initial purchase nor on the final liquidation), and dividends are not supported yet (`q` must be 0).

## Validation

Over 130 tests. They are designed to be **independent** of the code they check:

- the put is coded with N(-d2) and N(-d1), then checked with **put-call parity**;
- each Greek is compared with a **numerical derivative** (centred finite differences) of the price;
- relations between call and put (for example delta call - delta put = e^(-qT)) are tested separately;
- Monte Carlo must find Black-Scholes within 3 standard errors, on varied parameter sets (ATM, ITM, OTM, short and long maturities, zero and non-zero dividend);
- the standard error must decay like 1/√N, and results are reproducible with a fixed seed;
- simulated paths must have the exact theoretical mean and variance of the log-return at **every** date, not only at maturity;
- the hedging cost test rebuilds the total cost from Black-Scholes deltas with a closed sum, and the replication test compares the standard deviation of the P&L with an asymptotic formula and its slope in `1/√n`.

Every test was checked by **deliberately breaking the code** (wrong sign, missing capitalisation, wrong axis, `T` instead of `T - t_k` in the delta, ...) to make sure the expected test fails. Statistical tolerances are expressed in standard errors, not as arbitrary thresholds.

## Roadmap

| Phase | Content | Status |
|---|---|---|
| 1. Foundations | Black-Scholes, Greeks, European Monte Carlo | Done |
| 2. Hedging | Delta-hedging simulator: P&L, discrete rebalancing, transaction costs, wrong volatility | Done |
| 3. Structured product | Reverse convertible, then simplified autocall, priced by Monte Carlo | To do |
| 4. Realism | Volatility surface (market data), SVI, local volatility | Bonus |
| 5. Polish | Results notebooks, documentation | Ongoing |

## Limits of the model

- **Constant volatility**: Black-Scholes ignores the volatility smile observed on the market. The hedge uses one `sigma_impl` for the whole life of the option.
- **No jumps**: prices move continuously between rebalancing dates, so the `1/√n` law of the hedging error would not hold with gaps.
- **Simple costs**: proportional costs only, no bid-ask spread depending on liquidity, no market impact, and no cost on the initial purchase or the final liquidation.
- **European call only** for now, with no dividend in the hedging module and a single rate for lending and borrowing.
- **Rebalancing on a fixed calendar**, decided in advance, whatever the market does.
- **Monte Carlo without variance reduction** (antithetic variates not implemented yet).
- No real market data is used yet.

These limits are the specification of the next steps: a volatility surface built from market data, then local volatility (Dupire).

## Author

Damien Ledoux