from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
import glob
import os


# -----------------------------
# Paths
# -----------------------------
FIG_DIR = "outputs/figures/merge"
os.makedirs(FIG_DIR, exist_ok=True)

BASE_GLOB = "outputs/csv/baseline/NBEATSx/*.csv"
INV_GLOB = "outputs/csv/inventory/wti_DCOILWTICO_NBEATSx_h30_in252_steps1000_with_inv_delta5_CLIP2_test9.csv"


# -----------------------------
# Utilities
# -----------------------------
def latest_file(path_glob: str) -> str:
    files = [p for p in glob.glob(path_glob) if os.path.isfile(p)]
    if not files:
        raise FileNotFoundError(f"No files found for pattern: {path_glob}")
    return max(files, key=os.path.getmtime)


def detect_pred_col(df: pd.DataFrame) -> str:
    """
    Detect the main prediction column.

    Priority:
      1) Columns starting with known model prefixes; prefer a with-inventory variant if present.
      2) Otherwise, pick the first non-key column that is not an inventory feature column.
    """
    for prefix in ["PatchTST", "NBEATSx"]:
        cands = [c for c in df.columns if c.startswith(prefix)]
        if cands:
            with_inv = [c for c in cands if ("with" in c.lower() and "inv" in c.lower())]
            return with_inv[0] if with_inv else cands[0]

    base_cols = {"unique_id", "ds", "y", "inv", "units", "series"}
    cands = []
    for c in df.columns:
        cl = c.lower()
        if c in base_cols:
            continue
        if cl.startswith("inv"):
            continue
        cands.append(c)

    if not cands:
        raise ValueError(f"Cannot detect prediction column. Columns={list(df.columns)}")
    return cands[0]


def mae_rmse(y: pd.Series, yhat: pd.Series):
    ok = yhat.notna()
    if ok.sum() == 0:
        return np.nan, np.nan
    mae = mean_absolute_error(y[ok], yhat[ok])
    rmse = np.sqrt(mean_squared_error(y[ok], yhat[ok]))
    return mae, rmse


# -----------------------------
# Load latest baseline and inventory runs
# -----------------------------
base_path = latest_file(BASE_GLOB)
inv_path = latest_file(INV_GLOB)

print("Baseline:", base_path)
print("With inv:", inv_path)

base_df = pd.read_csv(base_path)
inv_df = pd.read_csv(inv_path)

base_df["ds"] = pd.to_datetime(base_df["ds"])
inv_df["ds"] = pd.to_datetime(inv_df["ds"])

base_pred_col = detect_pred_col(base_df)
inv_pred_col = detect_pred_col(inv_df)


# -----------------------------
# Merge on common keys
# -----------------------------
key_cols = ["unique_id", "ds"]
key_cols_y = ["unique_id", "ds", "y"] if ("y" in base_df.columns and "y" in inv_df.columns) else key_cols

merged = base_df[key_cols_y + [base_pred_col]].merge(
    inv_df[key_cols_y + [inv_pred_col]],
    on=key_cols_y,
    how="inner",
)

if len(merged) == 0:
    raise ValueError("Merged result is empty. Most likely the two runs use different ds grids or frequencies.")

plot_uid = merged["unique_id"].iloc[0]
g = merged[merged["unique_id"] == plot_uid].sort_values("ds").copy()

y_true = g["y"]
y_base = g[base_pred_col]
y_inv = g[inv_pred_col]

mae_b, rmse_b = mae_rmse(y_true, y_base)
mae_i, rmse_i = mae_rmse(y_true, y_inv)

print(f"\nUID={plot_uid}")
print(f"Baseline ({base_pred_col}): MAE={mae_b:.4f}, RMSE={rmse_b:.4f}")
print(f"WithInv  ({inv_pred_col}): MAE={mae_i:.4f}, RMSE={rmse_i:.4f}")


# -----------------------------
# Plot
# -----------------------------
x = g["ds"]
plt.figure(figsize=(12, 5))

plt.plot(x, y_true, label="Observed", color="black", linestyle="-", linewidth=2.3)
plt.plot(x, y_base, label=f"Baseline  MAE={mae_b:.4f}", linestyle="--", linewidth=1.8)
plt.plot(x, y_inv, label=f"With inventory  MAE={mae_i:.4f}", linestyle="-.", linewidth=1.8)

plt.title(f"WTI Forecast Comparison (UID={plot_uid}, n={len(g)})")
plt.xlabel("Date")
plt.ylabel("Price")

ax = plt.gca()
locator = mdates.AutoDateLocator(minticks=5, maxticks=8)
ax.xaxis.set_major_locator(locator)
ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))

plt.grid(True, linestyle="--", alpha=0.25)
plt.legend(frameon=False)
plt.tight_layout()

base_name = os.path.splitext(os.path.basename(base_path))[0]
inv_name = os.path.splitext(os.path.basename(inv_path))[0]
save_path = os.path.join(FIG_DIR, f"MERGE_PLOT__{base_name}__AND__{inv_name}.png")

plt.savefig(save_path, dpi=300, bbox_inches="tight")
plt.show()

print("Saved figure to:", save_path)