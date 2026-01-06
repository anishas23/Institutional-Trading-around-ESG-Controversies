# event_study_analysis.py
import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy import stats
import matplotlib.pyplot as plt

# ---------- 0. Settings ----------
returns_file = "returns.csv"   # output from your earlier script
event_date = pd.Timestamp("2023-06-28")

# estimation window: -120 to -11 days
estimation_start = event_date - pd.Timedelta(days=120)
estimation_end   = event_date - pd.Timedelta(days=11)

# event window: -10 to +10 days
event_start = event_date - pd.Timedelta(days=10)
event_end   = event_date + pd.Timedelta(days=10)

firms = ["ADANIGREEN.NS", "TATAPOWER.NS", "ONGC.NS", "COALINDIA.NS"]
market = "^NSEI"

# ---------- 1. Load returns ----------
returns = pd.read_csv(returns_file, index_col="Date", parse_dates=True)
# keep only required period to be safe
returns = returns.sort_index()

# ---------- 2. Estimate market model for each firm ----------
alphas = {}
betas = {}
estimation_data = {}

for firm in firms:
    est_df = returns.loc[estimation_start:estimation_end, [firm, market]].dropna()
    if len(est_df) < 30:
        print(f"Warning: small estimation sample for {firm}: {len(est_df)} observations")
    X = sm.add_constant(est_df[market])
    y = est_df[firm]
    model = sm.OLS(y, X).fit()
    alpha, beta = model.params["const"], model.params[market]
    alphas[firm] = alpha
    betas[firm] = beta
    estimation_data[firm] = est_df
    print(f"{firm}: alpha={alpha:.6f}, beta={beta:.6f}, n_est={len(est_df)}")

# ---------- 3. Compute ARs in the event window ----------
event_returns = returns.loc[event_start:event_end, firms + [market]].dropna()
# make sure event index is contiguous trading days present in your data
event_index = event_returns.index

AR = pd.DataFrame(index=event_index, columns=firms, dtype=float)

for firm in firms:
    alpha = alphas[firm]
    beta = betas[firm]
    # predicted normal return during event window:
    predicted = alpha + beta * event_returns[market]
    AR[firm] = event_returns[firm] - predicted

# Save daily ARs
AR.to_csv("AR_event_window.csv")
print("Saved AR_event_window.csv")

# ---------- 4. Compute CAR per firm (sum of ARs in the event window) ----------
CARs = AR.sum()
car_df = pd.DataFrame({
    "alpha": pd.Series(alphas),
    "beta": pd.Series(betas),
    "CAR": CARs
})
car_df.to_csv("CAR_results.csv")
print("Saved CAR_results.csv")
print("\nCARs (in %):")
print(car_df["CAR"].round(4))

# ---------- 5. Compute AAR (time series) and CAAR ----------
AAR = AR.mean(axis=1)            # mean across firms for each day
CAAR = AAR.cumsum()              # cumulative average abnormal return

aar_df = pd.DataFrame({"AAR": AAR, "CAAR": CAAR})
aar_df.to_csv("AAR_CAAR.csv")
print("Saved AAR_CAAR.csv")

# ---------- 6. Parametric tests ----------
# (a) Cross-sectional t-test on CARs: tests mean(CARs) = 0
t_stat, p_val = stats.ttest_1samp(CARs, 0.0)
print("\nParametric test: Cross-sectional one-sample t-test on CARs")
print(f"t = {t_stat:.4f}, p-value = {p_val:.4f}, mean(CAR) = {CARs.mean():.4f}")

# (b) t-test on AAR time series at each day: test AAR_t != 0 is trickier (small N),
# but we can compute t-statistic for CAAR final value using cross-sectional variance approximation:
# For small sample N=4, prefer to report cross-sectional t-test on CARs (above).

# ---------- 7. Non-parametric / rank-based tests ----------
# (a) Sign test on CARs: counts positive CARs vs negative
n = len(CARs)
k_pos = (CARs > 0).sum()
# binomial test (two-sided)
binom_p = stats.binomtest(k_pos, n, p=0.5, alternative='two-sided').pvalue

print("\nSign test on CARs (binomial):")
print(f"n={n}, positives={k_pos}, p-value={binom_p:.4f}")

# (b) Wilcoxon signed-rank test for CARs (requires at least 1 non-zero diff)
try:
    w_stat, w_p = stats.wilcoxon(CARs - 0.0)
    print("\nWilcoxon signed-rank test on CARs:")
    print(f"stat = {w_stat:.4f}, p-value = {w_p:.4f}")
except Exception as e:
    print("\nWilcoxon test could not be computed:", e)

# ---------- 8. Visualizations ----------


# Plot 1: CAR time-series for each firm (cumulative AR over event window days)
plt.figure(figsize=(8,5))
for firm in firms:
    car_series = AR[firm].cumsum()
    plt.plot(car_series.index, car_series.values, marker='o', label=firm)
plt.axvline(event_date, color='k', linestyle='--', label='Event date')
plt.title("Cumulative Abnormal Returns (CAR) by firm")
plt.xlabel("Date")
plt.ylabel("CAR (%)")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("CAR_by_firm.png")
print("Saved CAR_by_firm.png")
plt.close()

# Plot 2: CAAR (cumulative average abnormal return)
plt.figure(figsize=(8,5))
plt.plot(CAAR.index, CAAR.values, marker='o')
plt.axvline(event_date, color='k', linestyle='--', label='Event date')
plt.title("CAAR (Cumulative Average Abnormal Return)")
plt.xlabel("Date")
plt.ylabel("CAAR (%)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("CAAR.png")
print("Saved CAAR.png")
plt.close()

# ---------- 9. Print short summary ----------
print("\nSummary:")
print("- CAR values saved in CAR_results.csv")
print("- Daily ARs saved in AR_event_window.csv")
print("- AAR and CAAR saved in AAR_CAAR.csv")
print("- Figures saved: CAR_by_firm.png, CAAR.png")
print("\nNote: With only 4 firms, cross-sectional tests have low power. Report p-values and interpret cautiously.")
