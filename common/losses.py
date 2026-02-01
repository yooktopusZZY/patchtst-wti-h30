# losses.py
__all__ = ["BasePointLoss", "MAE", "MSE", "HuberLoss"]

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _divide_no_nan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Safe division that turns NaN/Inf into 0."""
    out = a / b
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _weighted_mean(losses: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Weighted mean over all elements."""
    return _divide_no_nan(torch.sum(losses * weights), torch.sum(weights))


class BasePointLoss(nn.Module):
    """
    Base class for point-wise forecasting losses.

    Args:
        horizon_weight: Optional 1D tensor/list with length H to weight each horizon step.
        outputsize_multiplier: How many outputs the loss expects per target.
        output_names: Names for each output column.
    """

    def __init__(
        self,
        horizon_weight: Optional[torch.Tensor] = None,
        outputsize_multiplier: Optional[int] = None,
        output_names: Optional[List[str]] = None,
    ):
        super().__init__()
        if horizon_weight is not None:
            horizon_weight = torch.as_tensor(horizon_weight, dtype=torch.float32).flatten()
        self.horizon_weight = horizon_weight
        self.outputsize_multiplier = outputsize_multiplier
        self.output_names = output_names or [""]
        self.is_distribution_output = False

    def domain_map(self, y_hat: torch.Tensor) -> torch.Tensor:
        """Hook for mapping raw model outputs into the valid domain."""
        return y_hat

    def _compute_weights(self, y: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        """
        Combine horizon weights and availability mask into a final per-element weight tensor.
        """
        if mask is None:
            mask = torch.ones_like(y)

        if self.horizon_weight is None:
            weights = torch.ones_like(mask)
        else:
            if mask.shape[1] != len(self.horizon_weight):
                raise ValueError("horizon_weight must have the same length as forecasting horizon H.")
            hw = self.horizon_weight.to(mask.device)[None, :, None]
            weights = torch.ones_like(mask) * hw

        return weights * mask


class MAE(BasePointLoss):
    """Mean Absolute Error."""

    def __init__(self, horizon_weight=None):
        super().__init__(horizon_weight=horizon_weight, outputsize_multiplier=1, output_names=[""])

    def forward(
        self,
        y: torch.Tensor,
        y_hat: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        y_insample: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        losses = torch.abs(y - y_hat)
        weights = self._compute_weights(y=y, mask=mask)
        return _weighted_mean(losses=losses, weights=weights)
    __call__ = forward


class MSE(BasePointLoss):
    """Mean Squared Error."""

    def __init__(self, horizon_weight=None):
        super().__init__(horizon_weight=horizon_weight, outputsize_multiplier=1, output_names=[""])

    def forward(
        self,
        y: torch.Tensor,
        y_hat: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        y_insample: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        losses = (y - y_hat) ** 2
        weights = self._compute_weights(y=y, mask=mask)
        return _weighted_mean(losses=losses, weights=weights)

    __call__ = forward


class HuberLoss(BasePointLoss):
    """Huber loss (a.k.a. SmoothL1) for robust regression."""

    def __init__(self, delta: float = 1.0, horizon_weight=None):
        super().__init__(horizon_weight=horizon_weight, outputsize_multiplier=1, output_names=[""])
        self.delta = float(delta)

    def forward(
        self,
        y: torch.Tensor,
        y_hat: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        y_insample: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        losses = F.huber_loss(y, y_hat, reduction="none", delta=self.delta)
        weights = self._compute_weights(y=y, mask=mask)
        return _weighted_mean(losses=losses, weights=weights)

    __call__ = forward