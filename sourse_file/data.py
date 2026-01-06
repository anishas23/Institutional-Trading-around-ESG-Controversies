import yfinance as yf
import pandas as pd
import numpy as np

# Step 1: Define tickers
tickers = ["ADANIGREEN.NS", "TATAPOWER.NS", "ONGC.NS", "COALINDIA.NS", "^NSEI"]

# Step 2: Define time period
start_date = "2020-01-01"
end_date = "2023-12-31"

# Step 3: Download data (this returns MultiIndex columns sometimes)
data = yf.download(tickers, start=start_date, end=end_date, auto_adjust=True)

# Step 4: If MultiIndex columns exist (e.g. ('Adj Close', 'ADANIGREEN.NS')), flatten them
if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.get_level_values(1)

# Step 5: Keep only needed tickers (Adj Close is already adjusted)
data = data[tickers]
data = data.dropna()

# Step 6: Save price data
data.to_csv("prices.csv")
print("✅ Prices saved as prices.csv")

# Step 7: Compute daily log returns
returns = np.log(data / data.shift(1)) * 100
returns = returns.dropna()

# Step 8: Save return data
returns.to_csv("returns.csv")
print("✅ Returns saved as returns.csv")
