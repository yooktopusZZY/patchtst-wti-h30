#run_patchtst_with_inv.py
import os
import numpy as np
import pandas as pd
import torch

from neuralforecast import NeuralForecast
from neuralforecast.models import PatchTST
from neuralforecast.losses.pytorch import HuberLoss

# ======================
# Config (simple & clear)
# ======================
WTI_PATH = "data/wti.csv"
INV_PATH = "data/eia_inventory.csv"
OUT_DIR = "outputs/csv/inventory"
os.makedirs(OUT_DIR, exist_ok=True)

DATASET = "wti"
MODEL_NAME = "PatchTST"
VARIANT = "with_inv_delta5"

FREQ = "B"          # business day frequency
H = 30              # forecast horizon
INPUT_SIZE = 252    # lookback window
MAX_STEPS = 1000
BATCH_SIZE = 8


# ==========================
# 1) Load WTI as long format
# ==========================
raw = pd.read_csv(WTI_PATH)

possible_date_cols = ["DATE", "Date", "observation_date"]
date_col = next((c for c in possible_date_cols if c in raw.columns), None)
if date_col is None:
    raise ValueError(f"Cannot find a date column. Found columns: {list(raw.columns)}")

# find numeric value columns (WTI series could have different names)
val_cols = [c for c in raw.columns if c != date_col]
y_cols = []
for c in val_cols:
    s = pd.to_numeric(raw[c], errors="coerce")
    if s.notna().any():
        y_cols.append(c)
if not y_cols:
    raise ValueError(f"No numeric value columns found. Candidates: {val_cols}")

raw[date_col] = pd.to_datetime(raw[date_col])
df = raw[[date_col] + y_cols].copy()

df_long = df.melt(
    id_vars=[date_col],
    value_vars=y_cols,
    var_name="unique_id",
    value_name="y",
).rename(columns={date_col: "ds"})

df_long["y"] = pd.to_numeric(df_long["y"], errors="coerce")
df_long = df_long.dropna(subset=["y"]).sort_values(["unique_id", "ds"]).reset_index(drop=True)


# ===================================
# 2) Load weekly inventory -> daily ffill
# ===================================
inv_raw = pd.read_csv(INV_PATH)
if ("ds" not in inv_raw.columns) or ("inv" not in inv_raw.columns):
    raise ValueError(f"Inventory CSV must contain columns: ds, inv. Found: {list(inv_raw.columns)}")

inv_raw["ds"] = pd.to_datetime(inv_raw["ds"])
inv_raw["inv"] = pd.to_numeric(inv_raw["inv"], errors="coerce")
inv_raw = inv_raw.dropna(subset=["inv"]).sort_values("ds")

dmin, dmax = df_long["ds"].min(), df_long["ds"].max()
daily_index = pd.date_range(dmin, dmax, freq=FREQ)

inv_daily = (
    inv_raw.set_index("ds")["inv"]
    .reindex(daily_index)
    .ffill()
    .rename("inv")
    .reset_index()
    .rename(columns={"index": "ds"})
)

df_long = df_long.merge(inv_daily, on="ds", how="left")
df_long["inv"] = df_long.groupby("unique_id")["inv"].ffill()

print("df_long columns:", df_long.columns.tolist())
print("inv NaN rate:", df_long["inv"].isna().mean())

# drop rows where y/inv is missing (basic cleaning)
df_long = df_long.dropna(subset=["y", "inv"]).sort_values(["unique_id", "ds"]).reset_index(drop=True)


# ==========================================
# 3) Feature engineering: inv_scaled & delta5
# ==========================================
# idea: delta (change) may be more informative than raw level
df_long["inv_scaled"] = df_long["inv"] / 1e6  # scale to ~0.x, easier for training
df_long["inv_lag5"] = df_long.groupby("unique_id")["inv_scaled"].shift(5)
df_long["inv_delta5"] = df_long["inv_scaled"] - df_long["inv_lag5"]

use_exogs = ["inv_scaled", "inv_delta5"]  # exogenous features used by the model
df_long = df_long.dropna(subset=["y"] + use_exogs).reset_index(drop=True)


# ==========================
# 4) Train/test split (last H points as test)
# ==========================
# avoid groupby.apply (FutureWarning)
train_parts = []
test_parts = []
for uid, g in df_long.groupby("unique_id", sort=False):
    g = g.sort_values("ds").reset_index(drop=True)
    if len(g) <= H:
        continue
    train_parts.append(g.iloc[:-H])
    test_parts.append(g.iloc[-H:])

train_df = pd.concat(train_parts, ignore_index=True)
test_df = pd.concat(test_parts, ignore_index=True)

keep_cols = ["unique_id", "ds", "y", "inv"] + use_exogs  # inv kept only for reference/debug
train_df = train_df[keep_cols].copy()
test_df = test_df[keep_cols].copy()


# ==========================================
# 5) Exog preprocessing: robust scaling + winsorize
# ==========================================
# (a) robust scale using TRAIN stats only (avoid leakage)
for c in use_exogs:
    med = train_df[c].median()
    iqr = train_df[c].quantile(0.75) - train_df[c].quantile(0.25)
    if (iqr == 0) or pd.isna(iqr):
        iqr = 1.0
    train_df[c] = (train_df[c] - med) / iqr
    test_df[c]  = (test_df[c]  - med) / iqr

# (b) winsorize (clip outliers) using TRAIN quantiles only
for c in use_exogs:
    lo = train_df[c].quantile(0.01)
    hi = train_df[c].quantile(0.99)
    # print some quick diagnostics (student-style sanity check)
    clip_rate_train = ((train_df[c] < lo) | (train_df[c] > hi)).mean()
    clip_rate_test  = ((test_df[c]  < lo) | (test_df[c]  > hi)).mean()
    print(f"[{c}] winsorize range=({lo:.3f}, {hi:.3f}), "
          f"clip_rate_train={clip_rate_train:.3%}, clip_rate_test={clip_rate_test:.3%}")

    train_df[c] = train_df[c].clip(lo, hi)
    test_df[c]  = test_df[c].clip(lo, hi)


# ==========================
# 6) Train PatchTST (historic exog)
# ==========================
model = PatchTST(
    h=H,
    input_size=INPUT_SIZE,
    max_steps=MAX_STEPS,
    batch_size=BATCH_SIZE,
    hist_exog_list=use_exogs,
    loss=HuberLoss(delta=2.0),
    learning_rate=5e-4,             # smaller LR to avoid oscillation
    optimizer=torch.optim.AdamW,     # AdamW for mild regularization
    optimizer_kwargs={"weight_decay": 1e-4},
)

nf = NeuralForecast(models=[model], freq=FREQ)
nf.fit(df=train_df)

pred_col = "PatchTST"
pred = nf.predict()

out = (
    test_df.merge(pred[["unique_id", "ds", pred_col]], on=["unique_id", "ds"], how="left")
    .sort_values(["unique_id", "ds"])
    .reset_index(drop=True)
)

# keep only valid aligned rows
out = out.dropna(subset=["y", pred_col]).copy()
out[f"{pred_col}_with_inv"] = out[pred_col]
out = out.drop(columns=[pred_col])

plot_uid = out["unique_id"].iloc[0]
run_name = f"{DATASET}_{plot_uid}_{MODEL_NAME}_h{H}_in{INPUT_SIZE}_steps{MAX_STEPS}_{VARIANT}_CLIP2_test9"
save_path = os.path.join(OUT_DIR, f"{run_name}.csv")
out.to_csv(save_path, index=False)

print("Saved:", save_path)
print(out.tail(10))