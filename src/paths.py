import numpy as np

def simulate_gbm_paths(S0, T, mu, sigma, n_steps, n_paths, q=0.0, seed=None):
    """Simulate price paths of a geometric Brownian motion on a regular grid.

    Uses the exact scheme, so there is no discretisation error at the grid
    dates, whatever the step size dt = T / n_steps:

        S_{t+dt} = S_t * exp((mu - q - sigma**2 / 2) * dt + sigma * sqrt(dt) * Z)

    where the Z are independent standard normal draws.

    Parameters
    ----------
    S0 : float
        Initial price.
    T : float
        Horizon in years.
    mu : float
        Annual drift, continuously compounded. Use mu = r to simulate under
        the risk-neutral measure (pricing).
    sigma : float
        Annual volatility.
    n_steps : int
        Number of time steps.
    n_paths : int
        Number of simulated paths.
    q : float, optional
        Continuous dividend yield (default 0).
    seed : int, optional
        Seed of the random generator. The same seed and shape give the same
        paths. If None (default), the paths differ at each call.

    Returns
    -------
    S : ndarray, shape (n_paths, n_steps + 1)
        One path per row. Column 0 is S0, column i is the price at
        t_i = i * T / n_steps.

    Raises
    ------
    ValueError
        If n_paths < 1 or n_steps < 1.
    """

    if n_paths < 1:
        raise ValueError(f"n_paths doit être >= 1, reçu : {n_paths}")
    if n_steps < 1:
        raise ValueError(f"n_steps doit être >= 1, reçu : {n_steps}")

    dt = T / n_steps

    rng = np.random.default_rng(seed)
    Z = rng.standard_normal(size=(n_paths,n_steps))

    log_increments = (mu-q-(sigma**2)/2)*dt + sigma*np.sqrt(dt)*Z # (n_paths, n_steps)

    zero_col = np.zeros((n_paths, 1))
    log_increments = np.concatenate([zero_col, log_increments], axis=1)  # (n_paths, n_steps+1)

    log_paths = np.log(S0) + np.cumsum(log_increments, axis=1)          # (n_paths, n_steps+1)

    S = np.exp(log_paths)
    return S

