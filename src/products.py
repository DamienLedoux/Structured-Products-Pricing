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