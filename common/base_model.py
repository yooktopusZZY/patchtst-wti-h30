# base_model.py
__all__ = ["DistributedConfig", "BaseModel"]

import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn
from pytorch_lightning.callbacks.early_stopping import EarlyStopping

import neuralforecast.losses.pytorch as losses
from neuralforecast.losses.pytorch import BasePointLoss, DistributionLoss
from neuralforecast import TemporalNorm


DISTRIBUTION_LOSSES = (losses.DistributionLoss, losses.PMM, losses.GMM, losses.NBMM)
MULTIQUANTILE_LOSSES = (losses.MQLoss, losses.HuberMQLoss)


@dataclass
class DistributedConfig:
    partitions_path: str
    num_nodes: int
    devices: int


@contextmanager
def _disable_torch_init():
    """
    Disable torch weight initialization temporarily.
    Useful when loading checkpoints: skip pointless init then overwrite weights.
    """
    def noop(*args, **kwargs):
        return

    kaiming_uniform = nn.init.kaiming_uniform_
    kaiming_normal = nn.init.kaiming_normal_
    xavier_uniform = nn.init.xavier_uniform_
    xavier_normal = nn.init.xavier_normal_

    nn.init.kaiming_uniform_ = noop
    nn.init.kaiming_normal_ = noop
    nn.init.xavier_uniform_ = noop
    nn.init.xavier_normal_ = noop
    try:
        yield
    finally:
        nn.init.kaiming_uniform_ = kaiming_uniform
        nn.init.kaiming_normal_ = kaiming_normal
        nn.init.xavier_uniform_ = xavier_uniform
        nn.init.xavier_normal_ = xavier_normal


def tensor_to_numpy(t: torch.Tensor) -> np.ndarray:
    """Convert torch tensor to numpy, handling bf16 safely."""
    if t.dtype == torch.bfloat16:
        return t.float().cpu().numpy()
    return t.cpu().numpy()


def _as_list(x):
    if x is None:
        return []
    return list(x)


class BaseModel(pl.LightningModule):
    EXOGENOUS_FUTR = True
    EXOGENOUS_HIST = True
    EXOGENOUS_STAT = True
    MULTIVARIATE = False
    RECURRENT = False

    # -----------------------------
    # helper: column-name -> index
    # -----------------------------
    @staticmethod
    def _col_indices(cols, names: Sequence[str]) -> List[int]:
        """
        Map a list of column names to integer indices.
        Supports pandas Index / list / tuple.
        """
        if names is None:
            return []
        if isinstance(names, str):
            names = [names]

        # pandas Index has get_loc / get_indexer
        if hasattr(cols, "get_indexer"):
            idx = cols.get_indexer(list(names)).tolist()
        else:
            # fall back to python list
            cols_list = list(cols)
            idx = [cols_list.index(n) for n in names]

        if any(i < 0 for i in idx):
            missing = [n for n, i in zip(names, idx) if i < 0]
            raise KeyError(f"Columns not found in temporal/static cols: {missing}")
        return idx

    def __init__(
        self,
        h: int,
        input_size: int,
        loss: Union[BasePointLoss, DistributionLoss, nn.Module],
        valid_loss: Union[BasePointLoss, DistributionLoss, nn.Module],
        learning_rate: float,
        max_steps: int,
        val_check_steps: int,
        batch_size: int,
        valid_batch_size: Optional[int],
        windows_batch_size: int,
        inference_windows_batch_size: Optional[int],
        start_padding_enabled: bool,
        training_data_availability_threshold: Union[float, List[float]] = 0.0,
        n_series: Optional[int] = None,
        n_samples: Optional[int] = 100,
        h_train: int = 1,
        inference_input_size: Optional[int] = None,
        step_size: int = 1,
        num_lr_decays: int = 0,
        early_stop_patience_steps: int = -1,
        scaler_type: str = "identity",
        futr_exog_list: Optional[List] = None,
        hist_exog_list: Optional[List] = None,
        stat_exog_list: Optional[List] = None,
        exclude_insample_y: Optional[bool] = False,
        drop_last_loader: Optional[bool] = False,
        random_seed: Optional[int] = 1,
        alias: Optional[str] = None,
        optimizer: Optional[type] = None,
        optimizer_kwargs: Optional[Dict] = None,
        lr_scheduler: Optional[type] = None,
        lr_scheduler_kwargs: Optional[Dict] = None,
        dataloader_kwargs=None,
        **trainer_kwargs,
    ):
        super().__init__()

        # ---- multivariate checks ----
        if self.MULTIVARIATE and n_series is None:
            raise ValueError(
                f"{type(self).__name__} is multivariate. Set n_series to number of series."
            )
        if not self.MULTIVARIATE:
            n_series = 1
        self.n_series = n_series
        self.n_predicts = 1

        # ---- input size protection ----
        if input_size < 1:
            input_size = 3 * h
            warnings.warn(f"input_size too small, set to 3*h={input_size}")

        if inference_input_size is None or inference_input_size < 1:
            inference_input_size = input_size

        if self.RECURRENT:
            input_size += 1
            inference_input_size += 1

        self.horizon_backup = h
        self.input_size_backup = input_size
        self.inference_input_size = inference_input_size
        self.h = h
        self.input_size = input_size
        self.step_size = step_size
        self.predict_horizon = h
        self.n_samples = n_samples
        self.h_train = h_train if self.RECURRENT else h  # only meaningful for recurrent

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            self.save_hyperparameters()

        self.random_seed = random_seed
        pl.seed_everything(self.random_seed, workers=True)

        # ---- losses ----
        self.loss = loss
        self.valid_loss = loss if valid_loss is None else valid_loss

        # ---- exogenous ----
        self.futr_exog_list = _as_list(futr_exog_list)
        self.hist_exog_list = _as_list(hist_exog_list)
        self.stat_exog_list = _as_list(stat_exog_list)
        self.futr_exog_size = len(self.futr_exog_list)
        self.hist_exog_size = len(self.hist_exog_list)
        self.stat_exog_size = len(self.stat_exog_list)

        if not self.EXOGENOUS_FUTR and self.futr_exog_size:
            raise ValueError(f"{type(self).__name__} does not support future exogenous.")
        if not self.EXOGENOUS_HIST and self.hist_exog_size:
            raise ValueError(f"{type(self).__name__} does not support historical exogenous.")
        if not self.EXOGENOUS_STAT and self.stat_exog_size:
            raise ValueError(f"{type(self).__name__} does not support static exogenous.")

        # ---- trainer args ----
        trainer_kwargs = {**trainer_kwargs, "max_steps": max_steps}
        if "max_epochs" in trainer_kwargs:
            raise ValueError("max_epochs is deprecated; use max_steps.")

        if early_stop_patience_steps > 0:
            trainer_kwargs.setdefault("callbacks", []).append(
                EarlyStopping(monitor="ptl/val_loss", patience=early_stop_patience_steps)
            )

        if trainer_kwargs.get("accelerator") is None and torch.cuda.is_available():
            trainer_kwargs["accelerator"] = "gpu"
        if trainer_kwargs.get("devices") is None and torch.cuda.is_available():
            trainer_kwargs["devices"] = -1
        trainer_kwargs.setdefault("enable_checkpointing", False)

        self.trainer_kwargs = trainer_kwargs
        self.max_steps = max_steps
        self.val_check_steps = val_check_steps
        self.windows_batch_size = windows_batch_size
        self.inference_windows_batch_size = (
            windows_batch_size if inference_windows_batch_size is None else inference_windows_batch_size
        )
        self.exclude_insample_y = bool(exclude_insample_y)
        self.drop_last_loader = bool(drop_last_loader)
        self.dataloader_kwargs = dataloader_kwargs

        # ---- padder ----
        if start_padding_enabled:
            self.padder_train = nn.ConstantPad1d((self.input_size - 1, self.h), 0.0)
        else:
            self.padder_train = nn.ConstantPad1d((0, self.h), 0.0)

        # ---- batch sizes ----
        self.batch_size = batch_size if not self.MULTIVARIATE else max(batch_size, self.n_series)
        self.valid_batch_size = self.batch_size if valid_batch_size is None else valid_batch_size

        # ---- optimizer / scheduler ----
        self.learning_rate = learning_rate
        self.optimizer = optimizer
        self.optimizer_kwargs = optimizer_kwargs or {}
        self.lr_scheduler = lr_scheduler
        self.lr_scheduler_kwargs = lr_scheduler_kwargs or {}
        self.num_lr_decays = num_lr_decays
        self.lr_decay_steps = max(max_steps // num_lr_decays, 1) if num_lr_decays > 0 else int(1e8)

        # ---- scaler ----
        self.scaler = TemporalNorm(
            scaler_type=scaler_type,
            dim=1,
            num_features=1 + len(self.hist_exog_list) + len(self.futr_exog_list),
        )

        # fit state
        self.val_size = 0
        self.test_size = 0
        self.validation_step_outputs: List[torch.Tensor] = []
        self.alias = alias

    def __repr__(self):
        return type(self).__name__ if self.alias is None else self.alias

    # -----------------------------
    # normalization 
    # -----------------------------
    def _get_temporal_exog_cols(self, temporal_cols):
        return list(set(self.hist_exog_list + self.futr_exog_list) & set(list(temporal_cols)))

    def _normalization(self, windows: Dict, y_idx: int) -> Dict:
        """
        Normalize (y + exogenous) using TemporalNorm.
        Critically: mask out the forecast horizon to avoid leakage.
        windows["temporal"]: [B, L+h, C, n_series]
        """
        temporal = windows["temporal"]
        temporal_cols = windows["temporal_cols"]

        exog_cols = self._get_temporal_exog_cols(temporal_cols)
        exog_idx = self._col_indices(temporal_cols, exog_cols)

        # channels we normalize: target + exogs
        data_idx = [y_idx] + exog_idx

        mask_idx = self._col_indices(temporal_cols, ["available_mask"])[0]
        temporal_mask = temporal[:, :, mask_idx, :].clone()  # [B, L+h, n_series]

        # avoid leakage: mask out horizon region
        if self.h > 0:
            temporal_mask[:, -self.h :, :] = 0.0

        temporal_data = temporal[:, :, data_idx, :]  # [B, L+h, 1+F, n_series]

        # TemporalNorm expects mask with an extra "channel" dim
        temporal_data = self.scaler.transform(x=temporal_data, mask=temporal_mask.unsqueeze(2))

        temporal[:, :, data_idx, :] = temporal_data
        windows["temporal"] = temporal
        return windows

    def _inv_normalization(self, y_hat: torch.Tensor, y_idx: int) -> torch.Tensor:
        add_channel_dim = y_hat.ndim > 3
        y_loc, y_scale = self._get_loc_scale(y_idx, add_channel_dim=add_channel_dim)
        return self.scaler.inverse_transform(z=y_hat, x_scale=y_scale, x_shift=y_loc)

    def _get_loc_scale(self, y_idx: int, add_channel_dim: bool = False):
        y_scale = self.scaler.x_scale[:, :, y_idx]
        y_loc = self.scaler.x_shift[:, :, y_idx]
        if add_channel_dim:
            y_scale = y_scale.unsqueeze(-1)
            y_loc = y_loc.unsqueeze(-1)
        return y_loc, y_scale

    # -----------------------------
    # parse windows
    # -----------------------------
    def _parse_windows(self, batch: Dict, windows: Dict):
        """
        windows["temporal"]: [B, L+h, C, n_series]
        Returns:
          insample_y:   [B, L, n_series]
          insample_mask:[B, L, n_series]
          outsample_y:  [B, h, n_series] or None
          outsample_mask:[B, h, n_series] or None
          hist_exog/futr_exog/stat_exog: shapes depend on uni/multi
        """
        y_idx = batch["y_idx"]
        temporal_cols = windows["temporal_cols"]
        mask_idx = self._col_indices(temporal_cols, ["available_mask"])[0]

        insample_y = windows["temporal"][:, : self.input_size, y_idx, :]          # [B, L, n_series]
        insample_mask = windows["temporal"][:, : self.input_size, mask_idx, :]    # [B, L, n_series]

        outsample_y = None
        outsample_mask = None
        if self.h > 0:
            outsample_y = windows["temporal"][:, self.input_size :, y_idx, :]       # [B, h, n_series]
            outsample_mask = windows["temporal"][:, self.input_size :, mask_idx, :] # [B, h, n_series]

        # recurrent: shift input by 1
        if self.RECURRENT and outsample_y is not None:
            insample_y = torch.cat((insample_y, outsample_y[:, :-1, :]), dim=1)
            insample_mask = torch.cat((insample_mask, outsample_mask[:, :-1, :]), dim=1)
            self.maintain_state = False

        hist_exog = None
        if self.hist_exog_list:
            idxs = self._col_indices(temporal_cols, self.hist_exog_list)
            if self.RECURRENT:
                hist_exog = windows["temporal"][:, :, idxs, :]      # [B, L+h, X, n_series]
                hist_exog[:, self.input_size :, :, :] = 0.0
                hist_exog = hist_exog[:, 1:, :, :]
            else:
                hist_exog = windows["temporal"][:, : self.input_size, idxs, :]  # [B, L, X, n_series]

            if not self.MULTIVARIATE:
                hist_exog = hist_exog.squeeze(-1)  # [B, L, X]
            else:
                # [B, L, X, n_series] -> [B, X, L, n_series]
                hist_exog = hist_exog.permute(0, 2, 1, 3)

        futr_exog = None
        if self.futr_exog_list:
            idxs = self._col_indices(temporal_cols, self.futr_exog_list)
            futr_exog = windows["temporal"][:, :, idxs, :]  # [B, L+h, F, n_series]
            if self.RECURRENT:
                futr_exog = futr_exog[:, 1:, :, :]

            if not self.MULTIVARIATE:
                futr_exog = futr_exog.squeeze(-1)  # [B, L+h, F]
            else:
                futr_exog = futr_exog.permute(0, 2, 1, 3)  # [B, F, L+h, n_series]

        stat_exog = None
        if self.stat_exog_list:
            static_cols = windows["static_cols"]
            idxs = self._col_indices(static_cols, self.stat_exog_list)
            stat_exog = windows["static"][:, idxs]

        if self.exclude_insample_y:
            insample_y = insample_y * 0

        return (
            insample_y,
            insample_mask,
            outsample_y,
            outsample_mask,
            hist_exog,
            futr_exog,
            stat_exog,
        )