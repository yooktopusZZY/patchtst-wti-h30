import os
import argparse
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import yaml

from neuralforecast import NeuralForecast
from common.modules import PatchTST
from common.losses import HuberLoss


# =========================
# Reproducibility utilities
# =========================
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # CPU-only ok; if later you run CUDA, you'd also set:
    # torch.cuda.manual_seed_all(seed)


# =========================
# Data utilities
# =========================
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

    median_delta = int(np.median(deltas))
    if median_delta == 1:
        return "D"
    return "B"


def make_regular(df_long: pd.DataFrame, freq: str) -> pd.DataFrame:
    """
    Regularize each time series onto the same time grid defined by `freq`.
    Missing timestamps are forward-filled to avoid leakage (only past info used).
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


def load_wti_long(wti_path: str) -> pd.DataFrame:
    raw = pd.read_csv(wti_path)

    possible_date_cols = ["DATE", "Date", "observation_date"]
    date_col = next((c for c in possible_date_cols if c in raw.columns), None)
    if date_col is None:
        raise ValueError(f"Cannot find a date column. Found columns: {list(raw.columns)}")

    val_cols = [c for c in raw.columns if c != date_col]
    if not val_cols:
        raise ValueError("Cannot find any value columns.")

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
    return df_long


def load_inventory_daily(inv_path: str, dmin: pd.Timestamp, dmax: pd.Timestamp, freq: str) -> pd.DataFrame:
    inv_raw = pd.read_csv(inv_path)
    if ("ds" not in inv_raw.columns) or ("inv" not in inv_raw.columns):
        raise ValueError(f"Inventory CSV must contain columns: ds, inv. Found: {list(inv_raw.columns)}")

    inv_raw["ds"] = pd.to_datetime(inv_raw["ds"])
    inv_raw["inv"] = pd.to_numeric(inv_raw["inv"], errors="coerce")
    inv_raw = inv_raw.dropna(subset=["inv"]).sort_values("ds")

    daily_index = pd.date_range(dmin, dmax, freq=freq)
    inv_daily = (
        inv_raw.set_index("ds")["inv"]
        .reindex(daily_index)
        .ffill()  # forward-fill: last released inventory stays valid until next release
        .rename("inv")
        .reset_index()
        .rename(columns={"index": "ds"})
    )
    return inv_daily


def split_last_h(df_long: pd.DataFrame, h: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train_parts, test_parts = [], []
    for uid, g in df_long.groupby("unique_id", sort=False):
        g = g.sort_values("ds").reset_index(drop=True)
        if len(g) <= h:
            continue
        train_parts.append(g.iloc[:-h])
        test_parts.append(g.iloc[-h:])
    train_df = pd.concat(train_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True)
    return train_df, test_df


def robust_scale_and_winsorize(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cols: List[str],
    q_low: float = 0.01,
    q_high: float = 0.99,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train_df = train_df.copy()
    test_df = test_df.copy()

    # robust scaling using TRAIN stats only
    for c in cols:
        med = train_df[c].median()
        iqr = train_df[c].quantile(0.75) - train_df[c].quantile(0.25)
        if (iqr == 0) or pd.isna(iqr):
            iqr = 1.0
        train_df[c] = (train_df[c] - med) / iqr
        test_df[c] = (test_df[c] - med) / iqr

    # winsorize using TRAIN quantiles only
    for c in cols:
        lo = train_df[c].quantile(q_low)
        hi = train_df[c].quantile(q_high)
        train_df[c] = train_df[c].clip(lo, hi)
        test_df[c] = test_df[c].clip(lo, hi)

    return train_df, test_df


# =========================
# Experiment runners
# =========================
def run_baseline(cfg: Dict) -> str:
    set_seed(int(cfg["seed"]))

    df_long = load_wti_long(cfg["paths"]["wti_csv"])
    sample_uid = df_long["unique_id"].iloc[0]
    sample_ds = df_long.loc[df_long["unique_id"] == sample_uid, "ds"]

    freq = cfg.get("freq", "auto")
    if freq == "auto":
        freq = infer_nf_freq(sample_ds)

    df_long = make_regular(df_long, freq=freq)

    h = int(cfg["h"])
    train_df, test_df = split_last_h(df_long, h=h)

    model = PatchTST(
        h=h,
        input_size=int(cfg["input_size"]),
        max_steps=int(cfg["max_steps"]),
        batch_size=int(cfg["batch_size"]),
        random_seed=int(cfg["seed"]),
    )

    nf = NeuralForecast(models=[model], freq=freq)
    nf.fit(df=train_df)
    pred = nf.predict()

    out = (
        test_df.sort_values(["unique_id", "ds"])
        .merge(pred.sort_values(["unique_id", "ds"]), on=["unique_id", "ds"], how="left")
    )

    out_dir = cfg["paths"]["out_dir"]
    os.makedirs(out_dir, exist_ok=True)

    dataset = cfg.get("dataset", "wti")
    model_name = cfg.get("model_name", "PatchTST")
    variant = cfg.get("variant", "baseline")
    run_name = f"{dataset}_{sample_uid}_{model_name}_h{h}_in{cfg['input_size']}_{variant}_freq{freq}_steps{cfg['max_steps']}"
    save_path = os.path.join(out_dir, f"{run_name}.csv")
    out.to_csv(save_path, index=False)

    print("[Baseline] Using freq:", freq)
    print("[Baseline] Saved:", save_path)
    print("[Baseline] NaN rate:\n", out.isna().mean())
    return save_path


def run_with_inv(cfg: Dict) -> str:
    set_seed(int(cfg["seed"]))

    # fixed freq for inventory alignment (business day is common for WTI)
    freq = cfg.get("freq", "B")

    df_long = load_wti_long(cfg["paths"]["wti_csv"])

    # inventory -> daily forward-fill within [dmin, dmax]
    dmin, dmax = df_long["ds"].min(), df_long["ds"].max()
    inv_daily = load_inventory_daily(
        cfg["paths"]["inv_csv"],
        dmin=dmin,
        dmax=dmax,
        freq=freq,
    )

    # merge
    df_long = df_long.merge(inv_daily, on="ds", how="left")
    df_long["inv"] = df_long.groupby("unique_id")["inv"].ffill()
    df_long = df_long.dropna(subset=["y", "inv"]).sort_values(["unique_id", "ds"]).reset_index(drop=True)

    # feature engineering
    scale_div = float(cfg["features"].get("inv_scale_div", 1e6))
    lag_k = int(cfg["features"].get("lag_k", 5))
    use_exogs = cfg["features"]["use_exogs"]

    df_long["inv_scaled"] = df_long["inv"] / scale_div
    df_long[f"inv_lag{lag_k}"] = df_long.groupby("unique_id")["inv_scaled"].shift(lag_k)
    df_long[f"inv_delta{lag_k}"] = df_long["inv_scaled"] - df_long[f"inv_lag{lag_k}"]

    # make sure required exogs exist
    for c in use_exogs:
        if c not in df_long.columns:
            raise ValueError(f"Missing engineered exog column: {c}. Available: {df_long.columns.tolist()}")

    df_long = df_long.dropna(subset=["y"] + use_exogs).reset_index(drop=True)

    # split
    h = int(cfg["h"])
    train_df, test_df = split_last_h(df_long, h=h)

    keep_cols = ["unique_id", "ds", "y", "inv"] + use_exogs
    train_df = train_df[keep_cols].copy()
    test_df = test_df[keep_cols].copy()

    # exog preprocessing (train-only stats)
    q_low = float(cfg["preprocess"].get("winsor_q_low", 0.01))
    q_high = float(cfg["preprocess"].get("winsor_q_high", 0.99))
    train_df, test_df = robust_scale_and_winsorize(train_df, test_df, cols=use_exogs, q_low=q_low, q_high=q_high)

    # model
    loss_cfg = cfg.get("loss", {})
    loss_name = loss_cfg.get("name", "huber").lower()
    if loss_name == "huber":
        loss = HuberLoss(delta=float(loss_cfg.get("delta", 2.0)))
    else:
        raise ValueError(f"Unsupported loss: {loss_name}. Only 'huber' is wired in this minimal runner.")

    optim_cfg = cfg.get("optimizer", {})
    lr = float(cfg.get("learning_rate", 5e-4))
    weight_decay = float(optim_cfg.get("weight_decay", 1e-4))

    model = PatchTST(
        h=h,
        input_size=int(cfg["input_size"]),
        max_steps=int(cfg["max_steps"]),
        batch_size=int(cfg["batch_size"]),
        hist_exog_list=use_exogs,
        loss=loss,
        learning_rate=lr,
        optimizer=torch.optim.AdamW,
        optimizer_kwargs={"weight_decay": weight_decay},
        random_seed=int(cfg["seed"]),
    )

    nf = NeuralForecast(models=[model], freq=freq)
    nf.fit(df=train_df)

    pred = nf.predict()
    pred_col = "PatchTST"

    out = (
        test_df.merge(pred[["unique_id", "ds", pred_col]], on=["unique_id", "ds"], how="left")
        .sort_values(["unique_id", "ds"])
        .reset_index(drop=True)
    )
    out = out.dropna(subset=["y", pred_col]).copy()
    out[f"{pred_col}_with_inv"] = out[pred_col]
    out = out.drop(columns=[pred_col])

    out_dir = cfg["paths"]["out_dir"]
    os.makedirs(out_dir, exist_ok=True)

    dataset = cfg.get("dataset", "wti")
    model_name = cfg.get("model_name", "PatchTST")
    variant = cfg.get("variant", "with_inv")
    sample_uid = out["unique_id"].iloc[0]
    run_name = f"{dataset}_{sample_uid}_{model_name}_h{h}_in{cfg['input_size']}_{variant}_freq{freq}_steps{cfg['max_steps']}"
    save_path = os.path.join(out_dir, f"{run_name}.csv")
    out.to_csv(save_path, index=False)

    print("[WithInv] Using freq:", freq)
    print("[WithInv] Exogs:", use_exogs)
    print("[WithInv] Saved:", save_path)
    return save_path


# =========================
# CLI
# =========================
def load_yaml(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PatchTST WTI forecasting (baseline + inventory exog)")
    p.add_argument("--baseline", action="store_true", help="Run baseline (univariate) experiment")
    p.add_argument("--with_inv", action="store_true", help="Run inventory exogenous experiment")

    p.add_argument("--config", type=str, default=None, help="Optional YAML config. If set, overrides defaults.")
    p.add_argument("--seed", type=int, default=None, help="Override seed")
    p.add_argument("--h", type=int, default=None, help="Override horizon")
    p.add_argument("--input_size", type=int, default=None, help="Override input size")
    return p.parse_args()


def apply_overrides(cfg: Dict, args: argparse.Namespace) -> Dict:
    cfg = dict(cfg)  # shallow copy
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.h is not None:
        cfg["h"] = args.h
    if args.input_size is not None:
        cfg["input_size"] = args.input_size
    return cfg


def main() -> None:
    args = parse_args()

    # default: if user did not specify, run both
    run_baseline_flag = args.baseline or (not args.baseline and not args.with_inv)
    run_with_inv_flag = args.with_inv or (not args.baseline and not args.with_inv)

    if run_baseline_flag:
        cfg_path = args.config or "configs/baseline.yaml"
        cfg = load_yaml(cfg_path)
        cfg = apply_overrides(cfg, args)
        run_baseline(cfg)

    if run_with_inv_flag:
        cfg_path = args.config or "configs/with_inv.yaml"
        cfg = load_yaml(cfg_path)
        cfg = apply_overrides(cfg, args)
        run_with_inv(cfg)


if __name__ == "__main__":
    main()