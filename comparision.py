import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.spatial.distance import jensenshannon
from scipy.stats import entropy

# -------------------------------------------------------
# LOAD ORIGINAL AND SYNTHETIC DATA
# -------------------------------------------------------

original_path = r"C:\Users\rayud\OneDrive\Pictures\Desktop\vae-gan\data.csv"
synthetic_path = r"C:\Users\rayud\OneDrive\Pictures\Desktop\vae-gan\synthetic_data.csv"

df_real = pd.read_csv(original_path)
df_syn = pd.read_csv(synthetic_path)

# Ensure same columns
if df_syn.shape[1] == df_real.shape[1]:
    df_syn.columns = df_real.columns
else:
    raise ValueError(
        f"Mismatch! Original has {df_real.shape[1]} cols, synthetic has {df_syn.shape[1]}."
    )

# -------------------------------------------------------
# CREATE "comparison" DIRECTORY
# -------------------------------------------------------

base_dir = os.path.dirname(original_path)
save_dir = os.path.join(base_dir, "comparison")

os.makedirs(save_dir, exist_ok=True)
print(f"Saving all comparison files to: {save_dir}")

# -------------------------------------------------------
# 1. SUMMARY STATISTICS
# -------------------------------------------------------

summary_real = df_real.describe()
summary_syn = df_syn.describe()

summary_real.to_csv(os.path.join(save_dir, "real_summary.csv"))
summary_syn.to_csv(os.path.join(save_dir, "synthetic_summary.csv"))

print("Saved summary statistics.")

# -------------------------------------------------------
# 2. ERROR METRICS
# -------------------------------------------------------

metrics = {}

for col in df_real.columns:
    y_true = df_real[col].values
    y_pred = df_syn[col].values

    # Match lengths
    min_len = min(len(y_true), len(y_pred))
    y_true = y_true[:min_len]
    y_pred = y_pred[:min_len]

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
    r2 = r2_score(y_true, y_pred)

    metrics[col] = [rmse, mae, mape, r2]

metrics_df = pd.DataFrame(metrics, index=["RMSE", "MAE", "MAPE", "R2"])
metrics_df.to_csv(os.path.join(save_dir, "error_metrics.csv"))

print("Saved RMSE/MAE/MAPE/R2 metrics.")

# -------------------------------------------------------
# 3. KL & JS DIVERGENCE
# -------------------------------------------------------

divergence = {}

for col in df_real.columns:
    p = df_real[col].value_counts(normalize=True).sort_index()
    q = df_syn[col].value_counts(normalize=True).sort_index()

    # Align lengths
    idx = p.index.union(q.index)
    p = p.reindex(idx, fill_value=1e-12)
    q = q.reindex(idx, fill_value=1e-12)

    kl = entropy(p, q)
    js = jensenshannon(p, q)

    divergence[col] = [kl, js]

divergence_df = pd.DataFrame(divergence, index=["KL Divergence", "JS Divergence"])
divergence_df.to_csv(os.path.join(save_dir, "distribution_divergence.csv"))

print("Saved KL & JS divergence.")

# -------------------------------------------------------
# 4. HISTOGRAMS FOR EACH COLUMN
# -------------------------------------------------------

for col in df_real.columns:
    plt.figure(figsize=(7,4))
    plt.hist(df_real[col], bins=30, alpha=0.6, label="Real")
    plt.hist(df_syn[col], bins=30, alpha=0.6, label="Synthetic")
    plt.title(f"Distribution Comparison — {col}")
    plt.legend()
    plt.savefig(os.path.join(save_dir, f"hist_{col}.png"))
    plt.close()

print("Saved histograms.")

# -------------------------------------------------------
# 5. CORRELATION HEATMAPS
# -------------------------------------------------------

plt.figure(figsize=(8,6))
plt.imshow(df_real.corr(), cmap="viridis")
plt.colorbar()
plt.title("Real Data Correlation Heatmap")
plt.savefig(os.path.join(save_dir, "real_correlation_heatmap.png"))
plt.close()

plt.figure(figsize=(8,6))
plt.imshow(df_syn.corr(), cmap="viridis")
plt.colorbar()
plt.title("Synthetic Data Correlation Heatmap")
plt.savefig(os.path.join(save_dir, "synthetic_correlation_heatmap.png"))
plt.close()

print("Saved heatmaps.")

# -------------------------------------------------------
# 6. SCATTER PLOTS
# -------------------------------------------------------

if df_real.shape[1] >= 2:
    c1, c2 = df_real.columns[:2]

    plt.figure(figsize=(6,5))
    plt.scatter(df_real[c1], df_real[c2], alpha=0.5)
    plt.title(f"Real Scatter ({c1} vs {c2})")
    plt.savefig(os.path.join(save_dir, "real_scatter.png"))
    plt.close()

    plt.figure(figsize=(6,5))
    plt.scatter(df_syn[c1], df_syn[c2], alpha=0.5)
    plt.title(f"Synthetic Scatter ({c1} vs {c2})")
    plt.savefig(os.path.join(save_dir, "synthetic_scatter.png"))
    plt.close()

    print("Saved scatter plots.")

# -------------------------------------------------------
# DONE
# -------------------------------------------------------

print("\n✔ Comparison Complete!")
print(f"All results saved in folder:\n{save_dir}")
