from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import glob
import pandas as pd
import os


# -----------------------------
# Paths
# -----------------------------
CSV_GLOB = "outputs/csv/baseline/PatchTST/*.csv"
FIG_DIR = "outputs/figures/baseline/PatchTST"

os.makedirs(FIG_DIR, exist_ok=True)


# -----------------------------
# Load the latest run
# -----------------------------
files = glob.glob(CSV_GLOB)
if not files:
    raise FileNotFoundError(f"No CSV files found under: {CSV_GLOB}")

csv_path = max(files, key=os.path.getmtime)
print("Plotting:", csv_path)

df = pd.read_csv(csv_path)
df["ds"] = pd.to_datetime(df["ds"])


# -----------------------------
# Detect prediction columns
# -----------------------------
base_cols = {"unique_id", "ds", "y"}
pred_cols = [c for c in df.columns if c not in base_cols]
if not pred_cols:
    raise ValueError(f"No prediction columns found. Columns={list(df.columns)}")


# -----------------------------
# Evaluate per series (strictly on non-missing predictions)
# -----------------------------
out_eval = df.dropna(subset=pred_cols, how="all").copy()

for uid, g in out_eval.groupby("unique_id"):
    y_true = g["y"]
    for col in pred_cols:
        y_hat = g[col]
        ok = y_hat.notna()
        if ok.sum() == 0:
            continue
        mae = mean_absolute_error(y_true[ok], y_hat[ok])
        rmse = np.sqrt(mean_squared_error(y_true[ok], y_hat[ok]))
        print(f"[{uid}] {col}: MAE={mae:.4f}, RMSE={rmse:.4f}, n={ok.sum()}")


# -----------------------------
# Plot the first series only
# -----------------------------
plot_uid = out_eval["unique_id"].iloc[0]
g = out_eval[out_eval["unique_id"] == plot_uid].sort_values("ds").copy()

x = g["ds"]
y_true = g["y"]

# Simple style rotation for multiple prediction columns
style_bank = [
    dict(color="blue",   linestyle="--", marker="o"),
    dict(color="orange", linestyle="-.", marker="s"),
    dict(color="green",  linestyle=":",  marker="^"),
    dict(color="purple", linestyle="--", marker="D"),
]

plt.figure(figsize=(12, 5))

# Observed series
plt.plot(
    x, y_true,
    label="Observed",
    color="black",
    linestyle="-",
    linewidth=2.3,
)

# Predicted series (compute MAE per line for the legend)
markevery = max(len(g) // 25, 1)
for i, col in enumerate(pred_cols):
    y_hat = g[col]
    ok = y_hat.notna()
    if ok.sum() == 0:
        continue

    mae_i = mean_absolute_error(y_true[ok], y_hat[ok])
    st = style_bank[i % len(style_bank)]

    plt.plot(
        x, y_hat,
        label=f"{col}  MAE={mae_i:.4f}",
        linewidth=1.8,
        markersize=3,
        markevery=markevery,
        **st,
    )

h = len(g)
plt.title(f"WTI Forecast (h={h})  |  UID={plot_uid}")
plt.xlabel("Date")
plt.ylabel("Price")

# Date axis formatting
ax = plt.gca()
locator = mdates.AutoDateLocator(minticks=5, maxticks=8)
ax.xaxis.set_major_locator(locator)
ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))

plt.grid(True, linestyle="--", alpha=0.25)
plt.legend(frameon=False)
plt.tight_layout()

run_name = os.path.splitext(os.path.basename(csv_path))[0]
save_path = os.path.join(FIG_DIR, f"{run_name}.png")
plt.savefig(save_path, dpi=300, bbox_inches="tight")
plt.show()

print("Saved figure to:", save_path)