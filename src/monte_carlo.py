import numpy as np
from scipy.stats import norm

def mc_european(S, K, T, r, sigma, q=0.0, option_type="call", n_paths=100_000, seed=None) :

    if n_paths < 2 :
        raise ValueError ("n_paths doit être >= 2")

    # Step 0 : seed
    rng = np.random.default_rng(seed)

    # Step 1 : N variables --> N(0,1)
    z = rng.standard_normal(size=n_paths)

    # Step 2 : final Price of each variables
    S_T = S*np.exp((r-q-sigma**2/2)*T + sigma*np.sqrt(T)*z)


    # Step 3 : le payoff dépend du type
    if option_type == "call":
        payoff = np.maximum(S_T - K, 0)
    elif option_type == "put":
        payoff = np.maximum(K - S_T, 0)
    else:
        raise ValueError(f"option_type doit être 'call' ou 'put', reçu : {option_type!r}")

    # Step 4 : discount
    actualized_payoffs = payoff * np.exp(-r*T)

    # Step 5 : today price
    price = actualized_payoffs.mean()

    # Step 6 : precision
    std = actualized_payoffs.std(ddof=1)
    standard_error = std / np.sqrt(n_paths)
    z_alpha = norm.ppf(0.975)
    ci_low, ci_high = price - z_alpha*standard_error, price + z_alpha*standard_error

    # Step 7 : return
    return price, standard_error, (ci_low, ci_high)


def mc_price(payoffs, T, r):
    """Monte Carlo price from simulated payoffs, paid at a single date or at
    path-dependent dates.

    Parameters
    ----------
    payoffs : ndarray, shape (n_paths,)
        Undiscounted amounts, simulated under the risk-neutral measure
        (drift r - q). Must be an ndarray, not a list.
    T : float or ndarray, shape (n_paths,)
        Payment date(s) in years. A float if every path pays at the same date
        (e.g. reverse convertible); an array of dates, one per path, if the
        payment date depends on the path (e.g. autocall). The discount factor
        exp(-r * T) is applied element-wise by broadcasting.
    r : continuous risk-free rate.

    Returns
    -------
    price : mean of the discounted payoffs.
    standard_error : sample std (ddof=1) of discounted payoffs / sqrt(n_paths).
    (ci_low, ci_high) : 95% confidence interval, price +/- 1.959964 * se.

    Raises
    ------
    ValueError if there are fewer than 2 payoffs.
    """
    n_paths = len(payoffs)

    if n_paths < 2:
        raise ValueError(f"n_paths = len(payoffs) must be >= 2, received: {n_paths}")

    disc_payoffs = np.exp(-r * T) * payoffs

    price = disc_payoffs.mean()

    std = disc_payoffs.std(ddof=1)
    se = std / np.sqrt(n_paths)
    z_alpha = norm.ppf(0.975)
    ci_low, ci_high = price - z_alpha * se, price + z_alpha * se

    return price, se, (ci_low, ci_high)