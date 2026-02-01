#fetch_eia_inventory.py
import os
import requests
import pandas as pd

SERIES_ID = "PET.WCESTUS1.W"  # Weekly U.S. Ending Stocks excluding SPR of Crude Oil
API_KEY = os.environ.get("EIA_API_KEY", "").strip()
if not API_KEY:
    raise ValueError("Missing API key. Set EIA_API_KEY and retry.")


url = f"https://api.eia.gov/v2/seriesid/{SERIES_ID}"
params = {"api_key": API_KEY}

r = requests.get(url, params=params, timeout=30)
r.raise_for_status()
j = r.json()

# EIA v2 commonly returns data under response.data
data = (j.get("response", {}) or {}).get("data", [])
if not data:
    raise ValueError("API returned no data rows. Check your key and series id.")

df = pd.DataFrame(data)
print("Columns:", df.columns.tolist())
print(df.head(3))


# Try to find date and value columns robustly
date_candidates = ["period", "date", "week", "end_date", "ds"]
val_candidates = ["value", "inventory", "stocks", "inv"]

date_col = next((c for c in date_candidates if c in df.columns), None)
val_col = next((c for c in val_candidates if c in df.columns), None)

if date_col is None or val_col is None:
    raise ValueError(
        f"Unexpected columns from API. Got: {list(df.columns)}\n"
        "Open the JSON once and adjust date/value column names."
    )

keep_cols = [date_col, val_col]
for c in ["units", "series"]:
    if c in df.columns:
        keep_cols.append(c)

out = df[keep_cols].copy()
out.rename(columns={date_col: "ds", val_col: "inv"}, inplace=True)
# Convert types: ds, inv, units, series
out["ds"] = pd.to_datetime(out["ds"])
out["inv"] = pd.to_numeric(out["inv"], errors="coerce")
out = out.dropna().sort_values("ds").reset_index(drop=True)

os.makedirs("data", exist_ok=True)
out.to_csv("data/eia_inventory.csv", index=False)
print("Saved:", "data/eia_inventory.csv", "rows:", len(out))
print(out.tail(5))
