import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp, entropy, wasserstein_distance
from scipy.spatial.distance import jensenshannon
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
ORIGINAL_PATH  = r"C:\Users\rayud\OneDrive\Pictures\Desktop\vae-gan\data.csv"
SYNTHETIC_PATH = r"C:\Users\rayud\OneDrive\Pictures\Desktop\vae-gan\synthetic_data.csv"

df_real = pd.read_csv(ORIGINAL_PATH)
df_syn  = pd.read_csv(SYNTHETIC_PATH)

if df_syn.shape[1] != df_real.shape[1]:
    raise ValueError("Column mismatch")

df_syn.columns = df_real.columns

base_dir = os.path.dirname(ORIGINAL_PATH)
save_dir = os.path.join(base_dir, "comparison")
os.makedirs(save_dir, exist_ok=True)

real  = df_real.values.astype(np.float32)
synth = df_syn.values.astype(np.float32)

# ─────────────────────────────────────────────
# 1. Distribution Statistics (Corrected KL/JS)
# ─────────────────────────────────────────────
print("=" * 60)
print("1. PER-FEATURE DISTRIBUTION STATISTICS")
print("=" * 60)

rows = []
for i, col in enumerate(df_real.columns):
    r = real[:, i]
    s = synth[:, i]

    bins = np.histogram_bin_edges(np.concatenate([r, s]), bins=50)

    r_hist, _ = np.histogram(r, bins=bins)
    s_hist, _ = np.histogram(s, bins=bins)

    r_hist = r_hist.astype(np.float64) + 1e-8
    s_hist = s_hist.astype(np.float64) + 1e-8

    r_hist /= r_hist.sum()
    s_hist /= s_hist.sum()

    ks_stat, ks_p = ks_2samp(r, s)
    kl  = float(entropy(r_hist, s_hist))
    js  = float(jensenshannon(r_hist, s_hist))
    wass = float(wasserstein_distance(r, s))

    rows.append({
        'Feature': col,
        'KS stat': round(ks_stat, 4),
        'KS p-value': round(ks_p, 4),
        'KL div': round(kl, 4),
        'JS div': round(js, 4),
        'Wasserstein': round(wass, 4),
        'Mean ': round(abs(r.mean() - s.mean()), 4),
        'Std ': round(abs(r.std() - s.std()), 4)
    })

    print(f"{col:<35} KS={ks_stat:.3f} JS={js:.3f} Wass={wass:.3f}")

stats_df = pd.DataFrame(rows)
stats_df.to_csv(os.path.join(save_dir, "distribution_stats.csv"), index=False)

# ─────────────────────────────────────────────
# 2. Correlation Structure (NaN-safe)
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("2. CORRELATION STRUCTURE")
print("=" * 60)

real_corr  = np.nan_to_num(np.corrcoef(real,  rowvar=False))
synth_corr = np.nan_to_num(np.corrcoef(synth, rowvar=False))

corr_mse = float(np.mean((real_corr - synth_corr) ** 2))
corr_mae = float(np.mean(np.abs(real_corr - synth_corr)))

print(f"Correlation MSE : {corr_mse:.6f}")
print(f"Correlation MAE : {corr_mae:.6f}")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
vmin, vmax = -1, 1

axes[0].imshow(real_corr, cmap='RdBu_r', vmin=vmin, vmax=vmax)
axes[0].set_title("Real Correlation")

axes[1].imshow(synth_corr, cmap='RdBu_r', vmin=vmin, vmax=vmax)
axes[1].set_title("Synthetic Correlation")

axes[2].imshow(real_corr - synth_corr, cmap='coolwarm', vmin=-0.5, vmax=0.5)
axes[2].set_title(f"Difference (MSE={corr_mse:.4f})")

plt.tight_layout()
plt.savefig(os.path.join(save_dir, "correlation_comparison.png"))
plt.close()

# ─────────────────────────────────────────────
# 3. PCA Overlap (Leakage Fixed)
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("3. PCA VISUAL OVERLAP")
print("=" * 60)

scaler = StandardScaler()
real_scaled = scaler.fit_transform(real)
synth_scaled = scaler.transform(synth)

pca = PCA(n_components=2)
real_pca = pca.fit_transform(real_scaled)
synth_pca = pca.transform(synth_scaled)

plt.figure(figsize=(7, 5))
plt.scatter(real_pca[:, 0], real_pca[:, 1],
            alpha=0.4, s=10, label='Real', color='steelblue')
plt.scatter(synth_pca[:, 0], synth_pca[:, 1],
            alpha=0.4, s=10, label='Synthetic', color='tomato')

plt.title(f"PCA Overlap (var explained: {pca.explained_variance_ratio_.sum():.1%})")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(save_dir, "pca_overlap.png"))
plt.close()

# ─────────────────────────────────────────────
# 4. TSTR (Correct Evaluation)
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("4. TRAIN-ON-SYNTHETIC TEST-ON-REAL")
print("=" * 60)

def tstr_score(X_train, y_train, X_test, y_test):
    model = RandomForestRegressor(n_estimators=100,
                                  random_state=42,
                                  n_jobs=-1)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    return r2_score(y_test, pred), mean_absolute_error(y_test, pred)

tstr_rows = []

for i, target_col in enumerate(df_real.columns):
    feat_idx = [j for j in range(real.shape[1]) if j != i]

    Xr = real[:, feat_idx]
    yr = real[:, i]

    Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(
        Xr, yr, test_size=0.2, random_state=42)

    # Baseline TRTR
    r2_trtr, _ = tstr_score(Xr_tr, yr_tr, Xr_te, yr_te)

    # TSTR
    Xs = synth[:, feat_idx]
    ys = synth[:, i]

    r2_tstr, _ = tstr_score(Xs, ys, Xr_te, yr_te)

    tstr_rows.append({
        'Target': target_col,
        'TRTR R²': round(r2_trtr, 4),
        'TSTR R²': round(r2_tstr, 4),
        'R² gap': round(r2_trtr - r2_tstr, 4)
    })

    print(f"{target_col:<35} TRTR={r2_trtr:.3f}  TSTR={r2_tstr:.3f}")

tstr_df = pd.DataFrame(tstr_rows)
tstr_df.to_csv(os.path.join(save_dir, "tstr_metrics.csv"), index=False)

avg_gap = tstr_df['R² gap'].mean()

# ─────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)

print(f"Avg KS stat       : {stats_df['KS stat'].mean():.4f}")
print(f"Avg JS divergence : {stats_df['JS div'].mean():.4f}")
print(f"Avg Wasserstein   : {stats_df['Wasserstein'].mean():.4f}")
print(f"Correlation MSE   : {corr_mse:.6f}")
print(f"Avg TSTR R² gap   : {avg_gap:.4f}")



print(f"\nAll files saved to: {save_dir}")
print("\n✔ Evaluation Complete!")
