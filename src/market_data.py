import pandas as pd
import numpy as np

def load_prices(path):
    """Return the daily close prices as a pandas Series indexed by date."""

    df = pd.read_csv(path, index_col=0, parse_dates=True) # read the CSV, using the first column 
                                                            #as a datetime index
    prices = df["Close"].sort_index() # keep the close prices only, in chronological order

    return prices

def rolling_volatility(prices, window=252): # 252 = trading days in a year
    """Annualised volatility of daily log returns over a trailing window."""

    log_returns = np.log(prices / prices.shift(1)).dropna()

    rolling_vol = np.sqrt(252) * log_returns.rolling(window).std(ddof=1).dropna()

    return rolling_vol