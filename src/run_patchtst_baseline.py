import os
import numpy as np
import pandas as pd
from neuralforecast import NeuralForecast
from neuralforecast.models import PatchTST


# -----------------------------
# Paths and baseline settings
# -----------------------------
csv_path = "data/wti.csv"

dataset = "wti"
model_name = "PatchTST"
variant = "baseline"

h = 30
input_size = 30
max_steps = 250
batch_size = 8
seed = 1

np.random.seed(seed)


# -----------------------------
# Utility functions
# -----------------------------
def infer_nf_freq(ds: pd.Series) -> str:
    """
    Infer a reasonable frequency string for NeuralForecast.

    For FRED WTI (DCOILWTICO), dates are often business days rather than calendar days.
    If pandas cannot infer a clean frequency, fall back to a conservative heuristic.
    """
    ds = pd.to_datetime(ds).sort_values().drop_duplicates()
    f = pd.infer_freq(ds)
    if f is not None:
        return f

    deltas = ds.diff().dropna().dt.days.values
    if len(deltas) == 0:
        return "D"

    # If the series behaves like business days (weekend gaps), use 'B'
    # Otherwise default to daily.
    median_delta = int(np.median(deltas))
    if median_delta == 1:
        return "D"
    return "B"


def make_regular(df_long: pd.DataFrame, freq: str) -> pd.DataFrame:
    """
    Regularize each time series onto the same time grid defined by `freq`.

    This prevents timestamp mismatches when NeuralForecast generates prediction dates.
    Missing timestamps are forward-filled, which only uses past information.
    """
    parts = []
    for uid, g in df_long.groupby("unique_id"):
        g = g.sort_values("ds").set_index("ds")
        g = g.asfreq(freq)
        g["unique_id"] = uid
        g["y"] = g["y"].ffill()
        g = g.dropna(subset=["y"])
        parts.append(g.reset_index())
    return pd.concat(parts, ignore_index=True)


# -----------------------------
# Load data (FRED-compatible)
# -----------------------------
raw = pd.read_csv(csv_path)

possible_date_cols = ["DATE", "Date", "observation_date"]
date_col = next((c for c in possible_date_cols if c in raw.columns), None)
if date_col is None:
    raise ValueError(f"Cannot find a date column. Found columns: {list(raw.columns)}")

val_cols = [c for c in raw.columns if c != date_col]
if not val_cols:
    raise ValueError("Cannot find any value columns.")

# Keep any column that contains at least some numeric values
y_cols = []
for c in val_cols:
    s = pd.to_numeric(raw[c], errors="coerce")
    if s.notna().any():
        y_cols.append(c)
if not y_cols:
    raise ValueError(f"No numeric value columns found. Candidates: {val_cols}")

raw[date_col] = pd.to_datetime(raw[date_col])

# Convert to NeuralForecast long format: unique_id, ds, y
df = raw[[date_col] + y_cols].copy()
df_long = df.melt(
    id_vars=[date_col],
    value_vars=y_cols,
    var_name="unique_id",
    value_name="y",
)
df_long.rename(columns={date_col: "ds"}, inplace=True)
df_long["y"] = pd.to_numeric(df_long["y"], errors="coerce")
df_long = df_long.dropna(subset=["y"]).sort_values(["unique_id", "ds"])


# -----------------------------
# Infer frequency and regularize timestamps
# -----------------------------
sample_uid = df_long["unique_id"].iloc[0]
sample_ds = df_long.loc[df_long["unique_id"] == sample_uid, "ds"]
freq = infer_nf_freq(sample_ds)

df_long = make_regular(df_long, freq)

print("Using freq:", freq)
print("Data range:", df_long["ds"].min(), "to", df_long["ds"].max())
print("Total rows:", len(df_long))


# -----------------------------
# Split: last h points as test set (per series)
# -----------------------------
train_df = df_long.groupby("unique_id", group_keys=False).apply(lambda x: x.iloc[:-h]).copy()
test_df = df_long.groupby("unique_id", group_keys=False).apply(lambda x: x.iloc[-h:]).copy()


# -----------------------------
# PatchTST baseline model
# -----------------------------
model = PatchTST(
    h=h,
    input_size=input_size,
    max_steps=max_steps,
    batch_size=batch_size,
    random_seed=seed,
)

nf = NeuralForecast(models=[model], freq=freq)
nf.fit(df=train_df)

# Predict next h steps after the end of the training segment
pred = nf.predict()


# -----------------------------
# Align by timestamps and export results
# -----------------------------
test_df = test_df.sort_values(["unique_id", "ds"]).copy()
pred = pred.sort_values(["unique_id", "ds"]).copy()

# Merge on (unique_id, ds) to ensure strict date alignment
out = test_df.merge(pred, on=["unique_id", "ds"], how="left")

print("Eval points after merge:", len(out))
print("NaN rate:\n", out.isna().mean())

os.makedirs("outputs/csv/baseline/PatchTST", exist_ok=True)

plot_uid = out["unique_id"].iloc[0]
run_name = f"{dataset}_{plot_uid}_{model_name}_h{h}_in{input_size}_{variant}_freq{freq}_maxsteps{max_steps}"
out.to_csv(f"outputs/csv/baseline/PatchTST/{run_name}.csv", index=False)

print(out.tail(10))
print("pred ds range:", pred["ds"].min(), pred["ds"].max())
print("test ds range:", test_df["ds"].min(), test_df["ds"].max())