import pandas as pd
import numpy as np
import statsmodels.api as sm

# Step 1: Load CAR results
car_df = pd.read_csv("CAR_results.csv", index_col=0)

# Rename index to 'Firm' for clarity
car_df.index.name = "Firm"

# Step 2: Create binary variable Yi = 1 if CAR > 0, else 0
car_df["Y"] = (car_df["CAR"] > 0).astype(int)

# Step 3: Add explanatory variables
# For small sample, we'll add some dummy/fake illustrative variables
# (since actual financial metrics like leverage, size aren't in your dataset)
# You can later replace these with real values if available

# Firm size (example: in ₹ crore, approximate)
firm_size = {
    "ADANIGREEN.NS": 180000,  # large renewable
    "TATAPOWER.NS": 90000,
    "ONGC.NS": 200000,
    "COALINDIA.NS": 150000
}

# Volatility (we'll compute from returns.csv)
returns = pd.read_csv("returns.csv", index_col="Date", parse_dates=True)
volatility = returns.std()  # daily std deviation of returns

# Create dataframe columns
car_df["log_size"] = np.log([firm_size[f] for f in car_df.index])
car_df["volatility"] = [volatility[f] for f in car_df.index]

# Energy sector dummy: 1 = renewable, 0 = conventional
renewable_firms = ["ADANIGREEN.NS", "TATAPOWER.NS"]
car_df["renewable_dummy"] = car_df.index.isin(renewable_firms).astype(int)

# Drop any missing
car_df = car_df.dropna()

# Step 4: Define dependent and independent variables
Y = car_df["Y"]
X = car_df[["log_size", "volatility", "renewable_dummy"]]
X = sm.add_constant(X)

# Step 5: Estimate Logit and Probit models
logit_model = sm.Logit(Y, X).fit(disp=False)
probit_model = sm.Probit(Y, X).fit(disp=False)

# Step 6: Show results
print("\n=== Logit Regression Results ===")
print(logit_model.summary())
print(f"\nPseudo-R² (Logit): {logit_model.prsquared:.4f}")

print("\n=== Probit Regression Results ===")
print(probit_model.summary())
print(f"\nPseudo-R² (Probit): {probit_model.prsquared:.4f}")

# Step 7: Save results
car_df.to_csv("logit_probit_data.csv")
print("\n✅ Saved data with variables as logit_probit_data.csv")
