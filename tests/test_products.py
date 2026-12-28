import numpy as np
import pytest
import monte_carlo as mc
import products as pr
import black_scholes as bs
import paths as ps

SEED = 42
N_PATHS = 200_000
T_PRICER = 1.0
R_PRICER = 0.05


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


# ----------------------------------------------------------------------------------------
# Autocall: deterministic test (no randomness), references computed by hand from the contract
# ----------------------------------------------------------------------------------------

# ----------------------------------------------------------------------------------------
# Autocall: shared base parameters for the property tests (monotonicity, se scaling)
# ----------------------------------------------------------------------------------------

# basic parameters for autocalls
AUTOCALL_BASE = dict(S0=100.0, N=100.0, T=3.0, m=3, r=0.05, sigma=0.2, q=0.0, b=1.0, p=0.7, c=0.08)

# utility function in order to lighten the script below
def _simulate_autocall(n_paths=N_PATHS):
    """Simulate paths with the base autocall parameters (n_steps = m)."""
    P = AUTOCALL_BASE
    return ps.simulate_gbm_paths(S0=P["S0"], T=P["T"], mu=P["r"], sigma=P["sigma"], n_steps=P["m"], n_paths=n_paths, q=P["q"], seed=SEED)


AUTOCALL_PARAMS = [
    # (S0, N, b, p, c, T, paths (S_1..S_m), expected X, expected theta)
    # SET 1
    (100.0, 100.0, 1.0, 0.7, 0.08, 3.0,
     [[105, 50, 40],     # called at 1 (low S_T on purpose)
      [95, 110, 60],     # called at 2 (low S_T on purpose)
      [90, 85, 102],     # called at 3 (last date is an observation date)
      [90, 80, 70],      # never called, S_T = P (inclusive): protected
      [90, 70, 45],      # never called, S_T < P: capital loss
      [95, 100, 60]],    # S_2 = B exactly (inclusive): called at 2
     [108, 116, 124, 100, 45, 116],
     [1, 2, 3, 3, 3, 2]),

    # SET 2
     (80.0, 150.0, 1.05, 0.6, 0.05, 2.0,    
      [[90, 70, 60, 55],    # called at 1
      [70, 60, 83, 85],     # called at 4
      [75, 84, 60, 50],     # S2 = B exactly (inclusive): called at 2
      [70, 60, 55, 48],     # never called, S_T = P exactly (inclusive): protected
      [50, 40, 30, 20],     # never called, S_T < P: capital loss
      [82, 79, 70, 50]],    # S1 in (80, 84): above S0, below B, never called
     [157.5, 180.0, 165.0, 150.0, 37.5, 150.0],
     [0.5, 2.0, 1.0, 2.0, 2.0, 2.0])   
    ]

AUTOCALL_IDS = ["base_m3", "m4_T2"]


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
    price, se, _ = mc.mc_price(payoffs=payoffs, T=T_PRICER, r=R_PRICER)
    assert price == pytest.approx(109 * np.exp(-R_PRICER * T_PRICER), rel=1e-6), "Error in price"
    assert se == pytest.approx(0, abs=1e-12), "Error in se (should be 0 for constant payoffs)"


def test_pricer_by_hand():
    payoffs = np.array([109, 109, 99, 59], dtype=float)

    theoretical_price = 94 * np.exp(-R_PRICER * T_PRICER)                   # mean 94 computed by hand
    theoretical_se = np.sqrt(1700 / 3) * np.exp(-R_PRICER * T_PRICER) / 2   # sample std (ddof=1) by hand, / sqrt(4)

    price, se, (ci_low, ci_high) = mc.mc_price(payoffs=payoffs, T=T_PRICER, r=R_PRICER)

    assert price == pytest.approx(theoretical_price, rel=1e-6), "Error in price"
    assert se == pytest.approx(theoretical_se, rel=1e-6), "Error in se"
    # the CI is checked against the returned price and se (it tests the CI formula only)
    assert ci_low == pytest.approx(price - 1.959964 * se, rel=1e-6), "Error in ci_low"
    assert ci_high == pytest.approx(price + 1.959964 * se, rel=1e-6), "Error in ci_high"


def test_pricer_too_few():
    with pytest.raises(ValueError, match="n_paths"):
        mc.mc_price(payoffs=np.array([100.0]), T=T_PRICER, r=R_PRICER)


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



# ----------------------------------------------------------------------------------------
# AUTOCALL PART
# ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("S0, N, b, p, c, T, paths, exp_X, exp_theta", AUTOCALL_PARAMS, ids=AUTOCALL_IDS)
def test_autocall_deterministic(S0, N, b, p, c, T, paths, exp_X, exp_theta):
    paths = np.array(paths, dtype=float)
    S = np.column_stack([np.full(len(paths), S0), paths])   # shape (n_paths, m + 1) and columns are S0
                                                            # and then paths in PARAMS
    X, theta = pr.autocall_payoff(S=S, N=N, b=b, p=p, c=c, T=T)
    assert X == pytest.approx(exp_X)
    assert theta == pytest.approx(exp_theta)


def test_autocall_too_few_columns():
    S = np.full((3, 1), 100.0)
    with pytest.raises(ValueError, match="columns"):
        pr.autocall_payoff(S=S, N=100.0, b=1.0, p=0.7, c=0.08, T=3.0)


def test_autocall_pricer_with_dates():
    payoffs = np.array([100.0, 100.0])
    dates = np.array([1.0, 2.0])
    r = 0.05
    a = 100 * np.exp(-r * 1.0)
    b = 100 * np.exp(-r * 2.0)

    price, se, _ = mc.mc_price(payoffs=payoffs, T=dates, r=r)

    assert price == pytest.approx((a+b)/2)   # (a + b) / 2
    assert se == pytest.approx(abs(a-b)/2)      # abs(a - b) / 2



@pytest.mark.parametrize("T, m", [(3.0, 3), (2.0, 4)], ids=["m3_T3", "m4_T2"])
def test_autocall_all_called_first_date(T, m):
    S0, N, c, r, sigma = 100.0, 100.0, 0.08, 0.03, 0.2

    S = ps.simulate_gbm_paths(S0=S0, T=T, mu=r, sigma=sigma, n_steps=m, n_paths=N_PATHS, seed=SEED)
    X, theta = pr.autocall_payoff(S=S, N=N, b=0.01, p=0.7, c=c, T=T)

    price, se, _ = mc.mc_price(payoffs=X, T=theta, r=r)

    assert price == pytest.approx(N * (1 + c) * np.exp(-r * T / m), rel=1e-9)
    assert se == pytest.approx(0, abs=1e-9)


AUTOCALL_CROSS_PARAMS = [
    # (S0, N, T, m, r, sigma, q)
    (100.0, 100.0, 3.0, 1, 0.05, 0.20, 0.00),   # m = 1, no dividend
    (100.0, 150.0, 3.0, 3, 0.05, 0.20, 0.02),   # dividend
    (120.0, 100.0, 5.0, 4, 0.03, 0.40, 0.02),   # S0 != 100, T != 3, other r, sigma
]

@pytest.mark.parametrize("S0, N, T, m, r, sigma, q", AUTOCALL_CROSS_PARAMS, ids=["m1", "m3_dividend", "m4_S0_120"])
def test_autocall_vs_reverse(S0, N, T, m, r, sigma, q):
    c_rc = 0.0  # no coupons for the reverse convertible
    S = ps.simulate_gbm_paths(S0=S0, T=T, mu=r, sigma=sigma, n_steps=m, n_paths=N_PATHS, q=q, seed=SEED)

    # 1. Autocall never called
    X, theta = pr.autocall_payoff(S=S, N=N, b=100.0, p=1.0, c=0.08, T=T)
    
    # 2. Reverse convertible on the same S (same paths)
    X_rc = pr.reverse_convertible_payoff(S=S, N=N, k=1.0, c=c_rc)

    # 3. Compare Never-called Autocall and reverse convertible
    assert X == pytest.approx(X_rc, abs = 1e-9), "Problem : Never called autocall != Reverse convertible on same paths"

    # 4. Check that theta = T everywhere (bc never called)
    assert theta == pytest.approx(T, abs = 1e-9), "Problem : Theta is not always equal to T"

    # 5. Check that the pricing remains accurate with regard to theory
    price, se, _ = mc.mc_price(payoffs=X, T=theta, r=r)
    ref = N*np.exp(-r*T) - (N/S0) * bs.bs_put(S0, S0, T, r, sigma, q)

    assert abs(price - ref) < 3*se, "Problem : The price is not accurate"


def test_autocall_price_increasing_in_c():
    # 1. Basic parameters
    P = AUTOCALL_BASE
    c1 = 0.04 # different coupons : c1 < c2
    c2 = 0.08

    # 2. Only one simulation of S, so we can compare only the coupon impact on price
    S = _simulate_autocall()

    # 3. Payoffs and then price
    payoff_c1, theta_1 = pr.autocall_payoff(S=S, N=P["N"], b=P["b"], p=P["p"], c=c1, T=P["T"])
    payoff_c2, theta_2 = pr.autocall_payoff(S=S, N=P["N"], b=P["b"], p=P["p"], c=c2, T=P["T"])
    price_autocall_c1, _, _ = mc.mc_price(payoffs=payoff_c1, T=theta_1, r=P["r"])
    price_autocall_c2, _, _ = mc.mc_price(payoffs=payoff_c2, T=theta_2, r=P["r"])

    # 4. Assert : price(c2) > price(c1), strictly
    # When autocall is called, payoff is N(1+tau*c), therefore it is increasing with c.
    # So, with all else equal, price of autocall with higher coupon should be higher than 
    # price of autocall with lower coupon because higher-coupon payoff is also higher.
    # That is what we check here :
    assert theta_1 == pytest.approx(theta_2), "Dates on which the autocalled is called should not be impacted by coupons"
    assert price_autocall_c2 > price_autocall_c1, "Problem : higher coupon autocall not more expensive than lower coupon one"
    # No need to check with the tolerance with se because same S (same paths so no noise)


def test_autocall_price_decreasing_in_p():
    # 1. Basic parameters
    P = AUTOCALL_BASE
    p1 = 0.6 # different p : p1 < p2
    p2 = 0.9

    # 2. Only one simulation of S, so we can compare only the coupon impact on price
    S = _simulate_autocall()

    # 3. Payoffs and then price for each p
    payoff_c1, theta_1 = pr.autocall_payoff(S=S, N=P["N"], b=P["b"], p=p1, c=P["c"], T=P["T"])
    payoff_c2, theta_2 = pr.autocall_payoff(S=S, N=P["N"], b=P["b"], p=p2, c=P["c"], T=P["T"])
    price_autocall_p1, _, _ = mc.mc_price(payoffs=payoff_c1, T=theta_1, r=P["r"])
    price_autocall_p2, _, _ = mc.mc_price(payoffs=payoff_c2, T=theta_2, r=P["r"])


    # 4. Assert theta1 == approx(theta2) (called).
    assert theta_1 == pytest.approx(theta_2), "Dates on which the autocalled is called should not be impacted by protective barrier"

    # 5. Assert: price(p2) < price(p1), strictly.
    # Path by path: called paths get the same amount (the call does not depend on p).
    # For a never-called path with p1*S0 <= S_T < p2*S0, the investor gets N with p1
    # but N*S_T/S0 < N with p2. No path receives more with p2, and some receive less,
    # so the mean must decrease (independant with the simulation).
    assert price_autocall_p2 < price_autocall_p1, "Problem : more protective autocall less expensive than lesser protective one"
    # No tolerance in se: same S, so no noise between the two prices.


def test_autocall_se_scaling():
    # basic parameters
    P = AUTOCALL_BASE
    S_large = _simulate_autocall(n_paths=N_PATHS)       
    S_small = _simulate_autocall(n_paths=N_PATHS // 4)  # different n_paths

    # 2. For each size, simulate paths, compute payoffs, calculate price and se
    payoff_large, theta_large = pr.autocall_payoff(S=S_large, N=P["N"], b=P["b"], p=P["p"], c=P["c"], T=P["T"])
    payoff_small, theta_small = pr.autocall_payoff(S=S_small, N=P["N"], b=P["b"], p=P["p"], c=P["c"], T=P["T"])
    _, se_large_n, _ = mc.mc_price(payoffs=payoff_large, T=theta_large, r=P["r"])
    _, se_small_n, _ = mc.mc_price(payoffs=payoff_small, T=theta_small, r=P["r"])

    # 3. Assert : se_small / 2 == approx(se_large, rel=0.05).
    assert se_small_n / 2 == pytest.approx(se_large_n, rel=0.05), "Problem : Theory is not met by simulation. Theory states 4 times greater the simulation, 2 times lower the se"

def test_autocall_buffer():
    P = AUTOCALL_BASE
    S = np.array([[100.0, 80.0, 60.0, 50.0]])  # never called, ends at 50%
    payoff, theta = pr.autocall_payoff(S=S, N=P["N"], b=P["b"], p=0.85, c=P["c"], T=P["T"], buffer = 0.15)
    expected_payoff = 65
    expected_theta = P["T"]
    assert payoff == expected_payoff, f"Payoff should be {expected_payoff}, but is {payoff}"
    assert theta == expected_theta, f"Theta should be {expected_theta}, but is {theta}"

# ----------------------------------------------------------------------------------------
# Fair coupon solver: bisection on a deterministic price function
# ----------------------------------------------------------------------------------------
SOLVER_TOL = 1e-8

SOLVER_PARAMS = [
    # (a, b, target, c_low, c_high, root) with price_fn(c) = a + b*c
    # root computed by hand: (target - a) / b
    (80.0,  50.0, 100.0, 0.0, 1.0, 0.4),     # (100 - 80) / 50
    (90.0,  20.0, 100.0, 0.0, 1.0, 0.5),     # (100 - 90) / 20, other slope
    (50.0, 200.0, 100.0, 0.0, 1.0, 0.25),    # (100 - 50) / 200, steep slope
    (60.0,  40.0,  96.0, 0.0, 1.0, 0.9),     # (96 - 60) / 40, root close to c_high
    (95.0, 100.0,  95.5, 0.0, 0.5, 0.005),   # (95.5 - 95) / 100, root close to c_low
    (80.0,  50.0, 100.0, 0.2, 0.6, 0.4),     # same root as set 1, narrower interval, c_low != 0
]
SOLVER_IDS = ["root_0.4", "root_0.5", "steep_slope", "root_near_high", "root_near_low",
              "narrow_interval"]

# Non-linear price function: price_fn(c) = 100 * exp(c), root chosen first
NONLINEAR_ROOT = 0.3
NONLINEAR_TARGET = 100.0 * np.exp(NONLINEAR_ROOT)

# Root not bracketed: price_fn(c) = 80 + 50*c, target = 100 (root = 0.4)
NOT_BRACKETED_PARAMS = [
    # (c_low, c_high)
    (0.5, 1.0),   # f(c_low) = 105 - 100 = +5 > 0 : root is to the left of the interval
    (0.0, 0.3),   # f(c_high) = 95 - 100 = -5 < 0 : root is to the right of the interval
]
NOT_BRACKETED_IDS = ["root_left_of_interval", "root_right_of_interval"]

# Invalid arguments
INVALID_PARAMS = [
    # (c_low, c_high, tol)
    (0.5, 0.2, 1e-8),    # c_low > c_high
    (0.3, 0.3, 1e-8),    # c_low == c_high
    (0.0, 1.0, 0.0),     # tol = 0
    (0.0, 1.0, -1e-8),   # tol < 0
]
INVALID_IDS = ["c_low_above_c_high", "c_low_equals_c_high", "tol_zero", "tol_negative"]

# Root exactly at an end of the interval: price_fn(c) = 80 + 50*c
BOUNDARY_PARAMS = [
    # (target, expected_root)
    (80.0, 0.0),     # f(c_low) = 0 exactly: root at the left end of [0, 1]
    (130.0, 1.0),    # f(c_high) = 0 exactly: root at the right end of [0, 1]
]
BOUNDARY_IDS = ["root_at_c_low", "root_at_c_high"]


@pytest.mark.parametrize("a, b, target, c_low, c_high, root", SOLVER_PARAMS, ids=SOLVER_IDS)
def test_bisect_linear(a, b, target, c_low, c_high, root):
    price_fn = lambda c: a + b * c
    c = pr.bisect_fair_coupon(price_fn, target, c_low, c_high, tol=SOLVER_TOL)
    assert abs(c - root) <= SOLVER_TOL   #(reference = hand-computed root)

def test_bisect_nonlinear():
    price_fn = lambda c: 100 * np.exp(c)   #(increasing, not a straight line)
    c0 = NONLINEAR_ROOT
    target = NONLINEAR_TARGET
    c_low, c_high = 0.0, 1.0
    c = pr.bisect_fair_coupon(price_fn, target, c_low, c_high, tol=SOLVER_TOL)

    # assert: bisect result close to c0 within tol
    assert abs(c - c0) <= SOLVER_TOL
    # idea: the reference root is chosen first, the target is derived from it,
    # so the reference is independent of the solver

@pytest.mark.parametrize("c_low, c_high", [(0.41, 1.5), (0.0, 0.39)], ids=["root_left", "root_right"])
def test_bisect_root_not_bracketed(c_low, c_high):
    price_fn = lambda c: 80 + 50 * c
    target = 100

    # case root_left : interval entirely to the right of 0.4 (f_low > 0)
    # case root_right: interval entirely to the left of 0.4 (f_high < 0)

    with pytest.raises(ValueError, match="bracketed"):
        pr.bisect_fair_coupon(price_fn, target, c_low, c_high, tol=SOLVER_TOL)
        # with pytest.raises(ValueError)


@pytest.mark.parametrize(
    "c_low, c_high, tol, msg",
    [
        (0.5, 0.4, 1e-8, "strictly lower"),     # c_low > c_high
        (0.4, 0.4, 1e-8, "strictly lower"),     # c_low == c_high
        (0.0, 1.0, 0.0, "strictly higher"),        # tol = 0
        (0.0, 1.0, -1e-8, "strictly higher"),      # tol < 0
    ],
    ids=["c_low_above_c_high", "c_low_equals_c_high", "tol_zero", "tol_negative"],
)

def test_bisect_invalid_arguments(c_low, c_high, tol, msg):
    price_fn = lambda c: 80 + 50 * c
    target = 100
    with pytest.raises(ValueError, match=msg):
        pr.bisect_fair_coupon(price_fn, target, c_low, c_high, tol=tol)


@pytest.mark.parametrize("target, root", BOUNDARY_PARAMS, ids=BOUNDARY_IDS)
def test_bisect_root_at_boundary(target, root):
    tol = SOLVER_TOL
    price_fn = lambda c: 80 + 50 * c
    c_low, c_high = 0.0, 1.0
    c = pr.bisect_fair_coupon(price_fn, target, c_low, c_high, tol=tol)
    assert abs(c - root) <= tol

def test_bisect_width_equals_tol():
    price_fn = lambda c: 80 + 50 * c
    target = 100
    c_low, c_high, tol = 0.0, 0.5, 0.5   # initial width == tol: the loop must not run
    c = pr.bisect_fair_coupon(price_fn, target, c_low, c_high, tol=tol)
    assert c == pytest.approx(0.25)      # midpoint of [0, 0.5], computed by hand