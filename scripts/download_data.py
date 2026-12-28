from pathlib import Path

import yfinance as yf

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DATA_DIR.mkdir(exist_ok=True)

df = yf.Ticker("^STOXX50E").history(period="max")
df.index = df.index.tz_localize(None)  # keep plain dates, drop the time zone
df.to_csv(DATA_DIR / "stoxx50.csv")

print(df.head())
print(df.shape[0])
print(df.index.min())
print(df.index.max())