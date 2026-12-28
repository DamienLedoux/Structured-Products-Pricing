import numpy as np
import pandas as pd

import market_data as md

def test_rolling_volatility_alternating_returns():
    a, n = 0.01, 10
    # 1. log returns: 0 first (starting price), then +a, -a, +a, -a... (40 values)
    log_returns = [0] + [a, -a] * 20

    # 2. prices = 100 * exp(cumulative sum of these returns), as a pd.Series
    prices = pd.Series(100 * np.exp(np.cumsum(log_returns)))

    # 3. result = md.rolling_volatility 
    result = md.rolling_volatility(prices = prices, window = n)

    # 4. expected = the theorical formula
    expected = a * np.sqrt((252*n/(n-1)))

    # 5. assert: every value of result is close to expected
    assert len(result) == 31, f"There should be 31 values. Number of values = {len(result)}"
    assert np.allclose(result, expected)