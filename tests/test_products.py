import numpy as np
import pytest
import monte_carlo as mc
import products as pr
import black_scholes as bs
import paths as ps

SEED = 42
N_PATHS = 200_000
T = 1.0
R = 0.05

# ----------------------------------------------------------------------------------------
# Deterministic payoff test (no randomness): references computed by hand from the contract
# ----------------------------------------------------------------------------------------
PAYOFF_PARAMS = [
    # (S0, S_T values, N, k, c, expected payoffs)
    (100.0, [120, 100, 90, 50], 100, 1.0, 0.09, [109, 109, 99, 59]),
    (125.0, [170, 125, 100, 40], 130, 0.8, 0.12, [145.6, 145.6, 145.6, 67.6]),  # K = 100
]

# ----------------------------------------------------------------------------------------
# Monte Carlo test parameters
# ----------------------------------------------------------------------------------------
MC_PARAMS = [
    # (S0, N, k, c, T, r, sigma, q)
    (100.0, 100.0, 1.0, 0.09, 1.0, 0.05, 0.20, 0.00),  # base case: k = 1, q = 0
    (100.0, 100.0, 1.0, 0.09, 1.0, 0.05, 0.20, 0.03),  # dividend yield
    (100.0, 130.0, 0.8, 0.12, 1.0, 0.05, 0.20, 0.00),  # k < 1 (K below spot), N != 100
    (100.0, 130.0, 1.1, 0.12, 2.0, 0.03, 0.30, 0.00),  # k > 1, T != 1, other r and sigma
    (85.0, 100.0, 1.0, 0.07, 0.5, 0.02, 0.15, 0.00),   # S0 != 100, short maturity
]
MC_IDS = ["base", "dividend", "k_0.8", "k_1.1_T_2", "S0_85_T_0.5"]

FAIR_PARAMS = [
    # (S0, k, T, r, sigma, q)
    (100.0, 1.0, 1.0, 0.05, 0.20, 0.00),  # base case
    (100.0, 0.8, 1.0, 0.05, 0.20, 0.00),  # k != 1: put strike is K = k * S0
    (120.0, 0.9, 2.0, 0.03, 0.25, 0.02),  # S0 != 100, T != 1, dividend
]
FAIR_IDS = ["base", "k_0.8", "S0_120_T_2_dividend"]


@pytest.mark.parametrize("S0, ST, N, k, c, expected", PAYOFF_PARAMS, ids=["base", "k_0.8_N_130"])
def test_payoff_deterministic(S0, ST, N, k, c, expected):
    S = np.column_stack([np.full(len(ST), S0), ST])  # shape (n_paths, 2)
    payoffs = pr.reverse_convertible_payoff(S=S, N=N, k=k, c=c)
    assert payoffs == pytest.approx(expected, rel=1e-6)


# ----------------------------------------------------------------------------------------
# Pricer alone (payoffs are given directly, so mc_price is tested independently)
# ----------------------------------------------------------------------------------------
def test_pricer_constant():
    payoffs = np.full(10, 109.0)
    price, se, _ = mc.mc_price(payoffs=payoffs, T=T, r=R)
    assert price == pytest.approx(109 * np.exp(-R * T), rel=1e-6), "Error in price"
    assert se == pytest.approx(0, abs=1e-12), "Error in se (should be 0 for constant payoffs)"


def test_pricer_by_hand():
    payoffs = np.array([109, 109, 99, 59], dtype=float)

    theoretical_price = 94 * np.exp(-R * T)                   # mean 94 computed by hand
    theoretical_se = np.sqrt(1700 / 3) * np.exp(-R * T) / 2   # sample std (ddof=1) by hand, / sqrt(4)

    price, se, (ci_low, ci_high) = mc.mc_price(payoffs=payoffs, T=T, r=R)

    assert price == pytest.approx(theoretical_price, rel=1e-6), "Error in price"
    assert se == pytest.approx(theoretical_se, rel=1e-6), "Error in se"
    # the CI is checked against the returned price and se (it tests the CI formula only)
    assert ci_low == pytest.approx(price - 1.959964 * se, rel=1e-6), "Error in ci_low"
    assert ci_high == pytest.approx(price + 1.959964 * se, rel=1e-6), "Error in ci_high"


def test_pricer_too_few():
    with pytest.raises(ValueError, match="n_paths"):
        mc.mc_price(payoffs=np.array([100.0]), T=T, r=R)


# ----------------------------------------------------------------------------------------
# Full chain: simulate_gbm_paths -> reverse_convertible_payoff -> mc_price
# ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("S0, N, k, c, T, r, sigma, q", MC_PARAMS, ids=MC_IDS)
def test_mc_vs_decomposition(S0, N, k, c, T, r, sigma, q):
    """MC price must match zero-coupon bond - (N/K) puts, within 3 standard errors."""
    K = k * S0
    # risk-neutral simulation: mu = r (the simulator subtracts q itself)
    S = ps.simulate_gbm_paths(S0=S0, T=T, mu=r, sigma=sigma, n_steps=1, n_paths=N_PATHS, q=q, seed=SEED)
    payoffs = pr.reverse_convertible_payoff(S=S, N=N, k=k, c=c)
    price, se, _ = mc.mc_price(payoffs=payoffs, T=T, r=r)

    ref = N * (1 + c) * np.exp(-r * T) - (N / K) * bs.bs_put(S0, K, T, r, sigma, q=q)
    assert abs(price - ref) < 3 * se, f"price={price:.4f}, ref={ref:.4f}, se={se:.4f}"


@pytest.mark.parametrize("S0, k, T, r, sigma, q", FAIR_PARAMS, ids=FAIR_IDS)
def test_fair_coupon(S0, k, T, r, sigma, q):
    """With the fair coupon c*, the product is issued at par: price = N.

    V0 = N(1+c)e^{-rT} - (N/K) P = N   =>   c* = e^{rT} - 1 + e^{rT} P / K,  K = k*S0.
    """
    N = 100.0
    K = k * S0
    P = bs.bs_put(S0, K, T, r, sigma, q=q)
    c_star = np.exp(r * T) - 1 + np.exp(r * T) * P / K
    assert np.ndim(c_star) == 0, "c_star must be a scalar (one put computed at spot S0)"

    S = ps.simulate_gbm_paths(S0=S0, T=T, mu=r, sigma=sigma, n_steps=1, n_paths=N_PATHS, q=q, seed=SEED)
    payoffs = pr.reverse_convertible_payoff(S=S, N=N, k=k, c=c_star)
    price, se, _ = mc.mc_price(payoffs=payoffs, T=T, r=r)

    assert abs(price - N) < 3 * se, f"price={price:.4f} vs N={N}, se={se:.4f}"


def test_extreme_k():
    """k = 0.01 (K = 1): the put is worth ~1e-100, so price = N(1+c)e^{-rT}.

    Every path ends above K, so all payoffs are identical and se = 0: a '3 * se'
    tolerance would be 0 and could never pass. We compare with a tiny relative
    tolerance instead (the neglected put is ~1e-100).
    """
    S0, N, k, c, T, r, sigma = 100.0, 100.0, 0.01, 0.09, 1.0, 0.05, 0.20
    S = ps.simulate_gbm_paths(S0=S0, T=T, mu=r, sigma=sigma, n_steps=1, n_paths=N_PATHS, seed=SEED)
    payoffs = pr.reverse_convertible_payoff(S=S, N=N, k=k, c=c)
    price, _, _ = mc.mc_price(payoffs=payoffs, T=T, r=r)

    assert price == pytest.approx(N * (1 + c) * np.exp(-r * T), rel=1e-9)


def test_independence_n_steps():
    """Only S_T matters: n_steps = 1 and n_steps = 12 give compatible prices."""
    S0, N, k, c, T, r, sigma = 100.0, 100.0, 1.0, 0.09, 1.0, 0.05, 0.20

    S1 = ps.simulate_gbm_paths(S0=S0, T=T, mu=r, sigma=sigma, n_steps=1, n_paths=N_PATHS, seed=SEED)
    S12 = ps.simulate_gbm_paths(S0=S0, T=T, mu=r, sigma=sigma, n_steps=12, n_paths=N_PATHS, seed=SEED + 1)  # independent sample
    p1, se1, _ = mc.mc_price(pr.reverse_convertible_payoff(S=S1, N=N, k=k, c=c), T=T, r=r)
    p12, se12, _ = mc.mc_price(pr.reverse_convertible_payoff(S=S12, N=N, k=k, c=c), T=T, r=r)

    # the two samples are independent, so the standard errors add in quadrature
    assert abs(p1 - p12) < 3 * np.sqrt(se1**2 + se12**2)