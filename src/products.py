import numpy as np


def reverse_convertible_payoff(S, N, k, c):
    """Amount received by the investor at maturity of a reverse convertible.

    The investor receives the coupon N*c in all cases. If the underlying ends
    at or above the strike K, the nominal N is repaid. Otherwise N/K shares
    are delivered, settled in cash at their value (N/K)*S_T.

    Parameters
    ----------
    S : ndarray, shape (n_paths, n_steps + 1)
        Simulated prices, e.g. from simulate_gbm_paths. Column 0 is S0 and
        the last column is S_T. Only these two columns are used.
    N : nominal.
    k : strike as a fraction of S0, so that K = k * S0.
    c : total coupon as a fraction of the nominal, paid at maturity.

    Returns
    -------
    payoffs : ndarray, shape (n_paths,)
        Amount received at maturity, from the investor's point of view,
        NOT discounted.
        Equal to N*(1+c) if S_T >= K, and N*c + (N/K)*S_T otherwise.
    """
    S0 = S[0, 0]
    K = k * S0
    S_T = S[:, -1]

    payoffs = np.where(S_T >= K, N * (1 + c), N * c + (N / K) * S_T)

    return payoffs


def autocall_payoff(S, N, b, p, c, T):
    """Amount and payment date of a simplified autocall, per path.

    Observation is discrete, on the dates t_i = i*T/m for i = 1..m, where
    m = S.shape[1] - 1. The product is called at the first date tau such that
    S_{t_tau} >= B = b*S0 (the last date t_m = T is also an observation date).
    Coupons are memorised: the coupon c is accrued each period and paid only
    at call.

    - Called at tau:            X = N*(1 + tau*c), paid at t_tau = tau*T/m.
    - Never called, S_T >= P:   X = N, paid at T (no coupon).
    - Never called, S_T < P:    X = N*S_T/S0, paid at T (cash settlement).

    with P = p*S0. Both barriers are inclusive (>=).

    Parameters
    ----------
    S : ndarray, shape (n_paths, m + 1)
        Simulated prices, e.g. from simulate_gbm_paths(..., n_steps=m).
        Column 0 is S0 (not an observation date), column i is the price at
        t_i. The function deduces m from the shape and cannot check it: the
        caller must simulate with n_steps = m, otherwise a finer grid would
        observe dates that are not in the contract.
    N : nominal.
    b : call barrier as a fraction of S0, so that B = b * S0.
    p : protection barrier as a fraction of S0 (p < b), so that P = p * S0.
    c : coupon per period, as a fraction of the nominal.
    T : maturity in years (last observation date).

    Returns
    -------
    X : ndarray, shape (n_paths,)
        Amount received by the investor, NOT discounted.
    theta : ndarray, shape (n_paths,)
        Payment date of each path, in years. Discount each flow with
        exp(-r * theta), not exp(-r * T).

    Raises
    ------
    ValueError if S has fewer than 2 columns.
    """

    if S.shape[1] < 2:
        raise ValueError(f"S must have >= 2 columns, received: {S.shape[1]}")

    S0 = S[0, 0]
    S_T = S[:, -1]
    m = S.shape[1] - 1      # number of observation dates
    B = b * S0              # call barrier (ceiling)
    P = p * S0              # protection barrier (floor)

    called = S[:, 1:] >= B  # True where the call barrier is breached (column 0 excluded)

    any_call = called.any(axis=1)   # True if the path is called at some date
    first_idx = called.argmax(axis=1)  # 0-based index of the first breach (unreliable if any_call is False)
    tau = first_idx + 1                  # observation number of the first breach (1..m)

    X = np.where(any_call, N*(1+tau*c), np.where(S_T >= P, N, N*(S_T/S0))) # payoff

    theta = np.where(any_call, tau*T/m, T) # payment date

    return X, theta