# PatchTST WTI Forecasting (Baseline + Inventory Exogenous)

This repository provides a minimal and reproducible codebase for **daily WTI spot price forecasting**
using **NeuralForecast/PatchTST**. It supports:

- **Baseline (univariate)**: Forecast WTI prices using only past values of the WTI series.
- **With exogenous signals**: Integrate weekly EIA crude oil inventories (frequency-mismatched) by aligning them to business days using forward-fill (with no future data leakage).

The code generates aligned CSV outputs for evaluation and plotting.

---

## Quick Start

### Environment
Tested with:
- Python 3.10+
- Windows 11
- pandas 2.3.3, numpy 2.2.6, pytorch-lightning 2.6.0
- torch 2.7.1+cpu, neuralforecast 3.1.4
- (See `requirements.txt`for full dependencies.)

Install via pip:
```bash
pip install -r requirements.txt
```

> If you use Conda, ensure the environment includes a compatible PyTorch build for your hardware.


## Data

We use publicly available data sources:

- **WTI Spot Price**: FRED series `DCOILWTICO` (daily,  business days)
- **Crude Oil Inventory**: EIA series `PET.WCESTUS1.W` (weekly)

This repo supports two ways to obtain data:

### Option A (recommended): Use included CSVs
Place the following files under `data/`:
- `data/wti.csv`
- `data/eia_inventory.csv`

### Option B: Fetch EIA inventory via API 
1. Set your API key as an environment variable:

- Windows PowerShell:
  ```powershell
  setx EIA_API_KEY "YOUR_KEY"
  ```
2. Restart your terminal, then run:
  ```bash
  python data/fetch_eia_inventory.py
  ```
  **Important**: Do NOT hardcode API keys or commit them to Git.


## Reproduce 

### (1)Baseline— PatchTST (Univariate)

Runs univariate forecasting and saves aligned results to: 
`outputs/csv/baseline/PatchTST/`

Run:
```bash
python main.py --baseline
```
### (2) PatchTST with Inventory Features
Adds historical exogenous inputs (weekly inventory) and saves results to:
`outputs/csv/inventory/`
Run:
```bash
python main.py --with_inv
```

### (3)Run both (default)
If no flags are provided, `main.py` runs both experiments:
```bash
python main.py
```
### (4) Override common parameters
```bash
python main.py --baseline --seed 7 --h 30 --input_size 180
python main.py --with_inv  --seed 7 --h 30 --input_size 252
```

> The default hyperparameters are defined in `configs/baseline.yaml` and `configs/with_inv.yaml`.


## Configs

Experiment settings are stored in:

- `configs/baseline.yaml`
- `configs/with_inv.yaml`

You may edit these directly or override selected fields via CLI flags (see examples above).

## Outputs

Both runs produce aligned CSVs containing:
- `unique_id`, `ds` (timestamp), `y` (ground truth)

- One or more predicted columns (e.g., `PatchTST` for baseline, and `PatchTST_with_inv` for the exogenous setting)

Example paths:

- `outputs/csv/baseline/PatchTST/*.csv`

- `outputs/csv/inventory/*.csv`

## Frequency Alignment Notes 

- The WTI series (FRED) behaves like a business-day series.
- To ensure alignment, we regularize to `B` (business-day frequency) and **forward-fill** missing days using only past values.

For **inventory data** (weekly):
- Weekly values are expanded to business days using forward-fill.
- This assumes the latest published value remains valid until the next release.
- This is a **non-leaky** standard approach for injecting lower-frequency indicators into daily models.

## Project Structure

```text
PATCHTST_OIL_FINAL/
  main.py                  # unified entry point
  configs/
    baseline.yaml
    with_inv.yaml
  data/
    wti.csv
    eia_inventory.csv
    fetch_eia_inventory.py
  src/                     # optional / legacy scripts (kept for reference)
    run_patchtst_baseline.py
    run_patchtst_with_inv.py
  plots/                   # optional plotting utilities
    base_plot_forecast.py
    merge_plot_forecast.py
  outputs/                 # generated artifacts (ignored by git)
  lightning_logs/          # training logs (ignored by git)
  .gitignore
  requirements.txt
  README.md
```

## Git Hygiene

The repository's `.gitignore` excludes

- `outputs/`, `lightning_logs/`
- Python cache files (e.g., `__pycache__/`)
- Jupyter checkpoints (e.g., `.ipynb_checkpoints/`)

## Reproducibility Tips

- Random seeds are set for `numpy` and `torch` for deterministic runs on the tested setup.

- Package versions are pinned in `requirements.txt`.

To freeze your exact environment:
```bash
pip freeze > requirements.lock.txt
``` 
Upload `requirements.lock.txt` as an additional artifact for full reproducibility.
## License and Citation

This codebase is intended for academic artifact usage only.

If you use this project or build on top of **NeuralForecast**, please cite:

```bibtex
@misc{olivares2022library_neuralforecast,
    author={Kin G. Olivares and
            Cristian Challú and
            Azul Garza and
            Max Mergenthaler Canseco and
            Artur Dubrawski},
    title = {{NeuralForecast}: User friendly state-of-the-art neural forecasting models.},
    year={2022},
    howpublished={{PyCon} Salt Lake City, Utah, US 2022},
    url={https://github.com/Nixtla/neuralforecast}
}
```