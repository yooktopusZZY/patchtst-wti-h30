"""
Minimal NBEATSx core 
"""
from typing import Tuple, List
import numpy as np
import torch
import torch.nn as nn


# -----------------------------
# Basis functions
# -----------------------------

class IdentityBasis(nn.Module):
    """Identity basis: directly splits theta into backcast and forecast parts."""

    def __init__(self, backcast_size: int, forecast_size: int, out_features: int = 1):
        super().__init__()
        self.backcast_size = backcast_size
        self.forecast_size = forecast_size
        self.out_features = out_features

    def forward(self, theta: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        backcast = theta[:, : self.backcast_size]
        forecast = theta[:, self.backcast_size :]
        forecast = forecast.reshape(theta.size(0), self.forecast_size, self.out_features)
        return backcast, forecast


class TrendBasis(nn.Module):
    """Polynomial trend basis for backcast/forecast."""

    def __init__(
        self,
        degree_of_polynomial: int,
        backcast_size: int,
        forecast_size: int,
        out_features: int = 1,
    ):
        super().__init__()
        self.out_features = out_features

        poly_size = degree_of_polynomial + 1

        back_basis = np.concatenate(
            [
                np.power(np.arange(backcast_size, dtype=float) / backcast_size, i)[None, :]
                for i in range(poly_size)
            ],
            axis=0,
        )
        futr_basis = np.concatenate(
            [
                np.power(np.arange(forecast_size, dtype=float) / forecast_size, i)[None, :]
                for i in range(poly_size)
            ],
            axis=0,
        )

        self.backcast_basis = nn.Parameter(torch.tensor(back_basis, dtype=torch.float32), requires_grad=False)
        self.forecast_basis = nn.Parameter(torch.tensor(futr_basis, dtype=torch.float32), requires_grad=False)

    def forward(self, theta: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        poly_size = self.forecast_basis.shape[0]

        back_theta = theta[:, :poly_size]                           # [B, P]
        futr_theta = theta[:, poly_size:].reshape(theta.size(0), poly_size, -1)  # [B, P, out_features]

        backcast = torch.einsum("bp,pt->bt", back_theta, self.backcast_basis)
        forecast = torch.einsum("bpq,pt->btq", futr_theta, self.forecast_basis)
        return backcast, forecast


class ExogenousBasis(nn.Module):
    """
    Exogenous basis (NBEATSx): uses future (and optionally static) exogenous features as basis.
    """

    def __init__(self, forecast_size: int):
        super().__init__()
        self.forecast_size = forecast_size

    def forward(self, theta: torch.Tensor, futr_exog: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # futr_exog: [B, L+H, X]
        back_basis = futr_exog[:, :-self.forecast_size, :].permute(0, 2, 1)   # [B, X, L]
        futr_basis = futr_exog[:, -self.forecast_size:, :].permute(0, 2, 1)   # [B, X, H]

        cut = futr_basis.shape[1]  # X
        back_theta = theta[:, cut:]                                # [B, L] style weights
        futr_theta = theta[:, :cut].reshape(theta.size(0), cut, -1) # [B, X, out_features]

        backcast = torch.einsum("bp,bpt->bt", back_theta, back_basis)
        forecast = torch.einsum("bpq,bpt->btq", futr_theta, futr_basis)
        return backcast, forecast


class SeasonalityBasis(nn.Module):
    """Fourier seasonality basis for backcast/forecast."""

    def __init__(
        self,
        harmonics: int,
        backcast_size: int,
        forecast_size: int,
        out_features: int = 1,
    ):
        super().__init__()
        self.out_features = out_features

        freq = np.append(
            np.zeros(1, dtype=float),
            np.arange(harmonics, harmonics / 2 * forecast_size, dtype=float) / harmonics,
        )[None, :]

        back_grid = -2 * np.pi * (np.arange(backcast_size, dtype=float)[:, None] / forecast_size) * freq
        futr_grid =  2 * np.pi * (np.arange(forecast_size, dtype=float)[:, None] / forecast_size) * freq

        back_cos = torch.tensor(np.transpose(np.cos(back_grid)), dtype=torch.float32)
        back_sin = torch.tensor(np.transpose(np.sin(back_grid)), dtype=torch.float32)
        futr_cos = torch.tensor(np.transpose(np.cos(futr_grid)), dtype=torch.float32)
        futr_sin = torch.tensor(np.transpose(np.sin(futr_grid)), dtype=torch.float32)

        self.backcast_basis = nn.Parameter(torch.cat([back_cos, back_sin], dim=0), requires_grad=False)
        self.forecast_basis = nn.Parameter(torch.cat([futr_cos, futr_sin], dim=0), requires_grad=False)

    def forward(self, theta: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        harm_size = self.forecast_basis.shape[0]

        back_theta = theta[:, :harm_size]
        futr_theta = theta[:, harm_size:].reshape(theta.size(0), harm_size, -1)

        backcast = torch.einsum("bp,pt->bt", back_theta, self.backcast_basis)
        forecast = torch.einsum("bpq,pt->btq", futr_theta, self.forecast_basis)
        return backcast, forecast


# -----------------------------
# Block
# -----------------------------

_ACTIVATIONS = ["ReLU", "Softplus", "Tanh", "SELU", "LeakyReLU", "PReLU", "Sigmoid"]


class NBEATSBlock(nn.Module):
    """
    One N-BEATS(x) block: MLP -> theta -> basis projection -> (backcast, forecast).
    """

    def __init__(
        self,
        input_size: int,
        h: int,
        futr_input_size: int,
        hist_input_size: int,
        stat_input_size: int,
        n_theta: int,
        mlp_units: List[List[int]],
        basis: nn.Module,
        dropout_prob: float,
        activation: str,
    ):
        super().__init__()

        if activation not in _ACTIVATIONS:
            raise ValueError(f"{activation} is not supported. Use one of: {_ACTIVATIONS}")
        act = getattr(nn, activation)()

        self.h = h
        self.input_size = input_size
        self.futr_input_size = futr_input_size
        self.hist_input_size = hist_input_size
        self.stat_input_size = stat_input_size
        self.dropout_prob = dropout_prob

        # MLP input is:
        # y_lags (L)
        # + hist_exog (L * hist_dim) flattened
        # + futr_exog ((L+H) * futr_dim) flattened
        # + stat_exog (stat_dim)
        mlp_in = (
            input_size
            + hist_input_size * input_size
            + futr_input_size * (input_size + h)
            + stat_input_size
        )

        layers = [nn.Linear(mlp_in, mlp_units[0][0])]
        for in_dim, out_dim in mlp_units:
            layers.append(nn.Linear(in_dim, out_dim))
            layers.append(act)
            if dropout_prob > 0:
                layers.append(nn.Dropout(p=dropout_prob))

        layers.append(nn.Linear(mlp_units[-1][1], n_theta))
        self.mlp = nn.Sequential(*layers)
        self.basis = basis

    def forward(
        self,
        insample_y: torch.Tensor,   # [B, L]
        futr_exog: torch.Tensor,    # [B, L+H, futr_dim]
        hist_exog: torch.Tensor,    # [B, L,   hist_dim]
        stat_exog: torch.Tensor,    # [B, stat_dim]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz = insample_y.size(0)
        x = insample_y

        if self.hist_input_size > 0:
            x = torch.cat([x, hist_exog.reshape(bsz, -1)], dim=1)

        if self.futr_input_size > 0:
            x = torch.cat([x, futr_exog.reshape(bsz, -1)], dim=1)

        if self.stat_input_size > 0:
            x = torch.cat([x, stat_exog.reshape(bsz, -1)], dim=1)

        theta = self.mlp(x)

        # ExogenousBasis needs futr_exog as basis; optionally append static features along time
        if isinstance(self.basis, ExogenousBasis):
            if self.futr_input_size > 0 and self.stat_input_size > 0:
                stat_rep = stat_exog.unsqueeze(1).expand(-1, futr_exog.shape[1], -1)
                basis_exog = torch.cat([futr_exog, stat_rep], dim=2)
            elif self.futr_input_size > 0:
                basis_exog = futr_exog
            elif self.stat_input_size > 0:
                basis_exog = stat_exog.unsqueeze(1).expand(-1, self.input_size + self.h, -1)
            else:
                raise ValueError("ExogenousBasis requires future and/or static exogenous inputs.")

            return self.basis(theta, basis_exog)

        return self.basis(theta)


# -----------------------------
# NBEATSx model (plain PyTorch)
# -----------------------------

class NBEATSx(nn.Module):
    """
    Plain PyTorch NBEATSx.

    This version keeps the original forward structure:
    - residual backcast (reversed)
    - additive forecast with a Naive1 level term
    - optional decomposition support via decompose_forecast
    """

    def __init__(
        self,
        h: int,
        input_size: int,
        futr_exog_size: int = 0,
        hist_exog_size: int = 0,
        stat_exog_size: int = 0,
        n_harmonics: int = 2,
        n_polynomials: int = 2,
        stack_types: List[str] = None,
        n_blocks: List[int] = None,
        mlp_units: List[List[int]] = None,
        dropout_prob_theta: float = 0.0,
        activation: str = "ReLU",
        shared_weights: bool = False,
        out_features: int = 1,
        decompose_forecast: bool = False,
    ):
        super().__init__()

        if stack_types is None:
            stack_types = ["identity", "trend", "seasonality"]
        if n_blocks is None:
            n_blocks = [1, 1, 1]
        if mlp_units is None:
            mlp_units = 3 * [[512, 512]]

        # The original paper/model avoids degenerate seasonal/trend when h=1
        if h == 1 and (("seasonality" in stack_types) or ("trend" in stack_types)):
            raise ValueError("h=1 is incompatible with 'seasonality' or 'trend' stacks.")

        self.h = h
        self.input_size = input_size
        self.futr_exog_size = futr_exog_size
        self.hist_exog_size = hist_exog_size
        self.stat_exog_size = stat_exog_size
        self.out_features = out_features
        self.decompose_forecast = decompose_forecast

        self.blocks = nn.ModuleList(
            self._create_stack(
                h=h,
                input_size=input_size,
                futr_input_size=futr_exog_size,
                hist_input_size=hist_exog_size,
                stat_input_size=stat_exog_size,
                stack_types=stack_types,
                n_blocks=n_blocks,
                mlp_units=mlp_units,
                dropout_prob_theta=dropout_prob_theta,
                activation=activation,
                shared_weights=shared_weights,
                n_polynomials=n_polynomials,
                n_harmonics=n_harmonics,
            )
        )

    def _create_stack(
        self,
        h: int,
        input_size: int,
        futr_input_size: int,
        hist_input_size: int,
        stat_input_size: int,
        stack_types: List[str],
        n_blocks: List[int],
        mlp_units: List[List[int]],
        dropout_prob_theta: float,
        activation: str,
        shared_weights: bool,
        n_polynomials: int,
        n_harmonics: int,
    ):
        blocks = []
        for i, stype in enumerate(stack_types):
            for b in range(n_blocks[i]):
                if shared_weights and b > 0:
                    blocks.append(blocks[-1])
                    continue

                if stype == "seasonality":
                    n_theta = 2 * (self.out_features + 1) * int(np.ceil(n_harmonics / 2 * h) - (n_harmonics - 1))
                    basis = SeasonalityBasis(
                        harmonics=n_harmonics,
                        backcast_size=input_size,
                        forecast_size=h,
                        out_features=self.out_features,
                    )

                elif stype == "trend":
                    n_theta = (self.out_features + 1) * (n_polynomials + 1)
                    basis = TrendBasis(
                        degree_of_polynomial=n_polynomials,
                        backcast_size=input_size,
                        forecast_size=h,
                        out_features=self.out_features,
                    )

                elif stype == "identity":
                    n_theta = input_size + self.out_features * h
                    basis = IdentityBasis(
                        backcast_size=input_size,
                        forecast_size=h,
                        out_features=self.out_features,
                    )

                elif stype == "exogenous":
                    if futr_input_size + stat_input_size <= 0:
                        raise ValueError("exogenous stack requires future and/or static exogenous inputs.")
                    n_theta = 2 * (futr_input_size + stat_input_size)
                    basis = ExogenousBasis(forecast_size=h)

                else:
                    raise ValueError(f"Unknown stack type: {stype}")

                blocks.append(
                    NBEATSBlock(
                        input_size=input_size,
                        h=h,
                        futr_input_size=futr_input_size,
                        hist_input_size=hist_input_size,
                        stat_input_size=stat_input_size,
                        n_theta=n_theta,
                        mlp_units=mlp_units,
                        basis=basis,
                        dropout_prob=dropout_prob_theta,
                        activation=activation,
                    )
                )

        return blocks

    def forward(self, windows_batch: dict) -> torch.Tensor:
        # Expected shapes:
        # insample_y:   [B, L, 1] or [B, L]
        # insample_mask:[B, L, 1] or [B, L]
        # futr_exog:    [B, L+H, futr_dim]
        # hist_exog:    [B, L,   hist_dim]
        # stat_exog:    [B, stat_dim]
        insample_y = windows_batch["insample_y"]
        insample_mask = windows_batch["insample_mask"]

        if insample_y.dim() == 3:
            insample_y = insample_y.squeeze(-1)
        if insample_mask.dim() == 3:
            insample_mask = insample_mask.squeeze(-1)

        futr_exog = windows_batch.get("futr_exog", None)
        hist_exog = windows_batch.get("hist_exog", None)
        stat_exog = windows_batch.get("stat_exog", None)

        # Default empty tensors if a stack expects them but user passes None
        if futr_exog is None:
            futr_exog = insample_y.new_zeros(insample_y.size(0), self.input_size + self.h, 0)
        if hist_exog is None:
            hist_exog = insample_y.new_zeros(insample_y.size(0), self.input_size, 0)
        if stat_exog is None:
            stat_exog = insample_y.new_zeros(insample_y.size(0), 0)

        # Backcast residuals are handled in reverse time (original N-BEATS convention)
        residuals = insample_y.flip(dims=(-1,))
        mask = insample_mask.flip(dims=(-1,))

        # Naive1 level term (start from last observed value)
        forecast = insample_y[:, -1:, None]  # [B, 1, 1]
        parts = [forecast.repeat(1, self.h, 1)]

        for block in self.blocks:
            backcast, block_forecast = block(
                insample_y=residuals,
                futr_exog=futr_exog,
                hist_exog=hist_exog,
                stat_exog=stat_exog,
            )
            residuals = (residuals - backcast) * mask
            forecast = forecast + block_forecast

            if self.decompose_forecast:
                parts.append(block_forecast)

        if self.decompose_forecast:
            # [B, n_parts, H] for univariate output_features=1
            parts = torch.stack(parts, dim=0).permute(1, 0, 2, 3).squeeze(-1)
            return parts

        return forecast