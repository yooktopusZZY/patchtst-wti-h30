# modules.py
import torch
import torch.nn as nn

class RevIN(nn.Module):  
    """Reversible Instance Normalization for time series forecasting.  

    Normalizes time series data by removing the mean (or last value) and scaling by   
    standard deviation. The normalization can be reversed after model predictions to   
    restore the original scale. Optionally includes learnable affine parameters for   
    additional transformation flexibility.  

    Args:  
        num_features (int): The number of features or channels in the time series.  
        eps (float): A value added for numerical stability.
        affine (bool): If True, RevIN has learnable affine parameters (weight and bias).   
        subtract_last (bool): If True, subtracts the last value instead of the mean   
            in normalization.  
        non_norm (bool): If True, no normalization is performed (identity operation).

    Returns:
        (torch.Tensor): Normalized tensor (if mode="norm") or denormalized tensor
            (if mode="denorm") of the same shape as the input [batch, seq_len, num_features].

    Notes:
        - The forward method requires a mode parameter: "norm" for normalization or
          "denorm" for denormalization.
        - Statistics (mean/last and stdev) are computed during normalization and stored
          for use in denormalization.
        - If affine=True, learnable parameters are initialized as weight=1 and bias=0.
        - The subtract_last option is useful for non-stationary time series.
        - Used in models like PatchTST for input preprocessing.
    """

    def __init__(
        self,
        num_features: int,
        eps=1e-5,
        affine=False,
        subtract_last=False,
        non_norm=False,
    ):
        super(RevIN, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.subtract_last = subtract_last
        self.non_norm = non_norm
        if self.affine:
            self._init_params()

    def forward(self, x, mode: str):
        if mode == "norm":
            self._get_statistics(x)
            x = self._normalize(x)
        elif mode == "denorm":
            x = self._denormalize(x)
        else:
            raise NotImplementedError
        return x

    def _init_params(self):
        # initialize RevIN params: (C,)
        self.affine_weight = nn.Parameter(torch.ones(self.num_features))
        self.affine_bias = nn.Parameter(torch.zeros(self.num_features))

    def _get_statistics(self, x):
        dim2reduce = tuple(range(1, x.ndim - 1))
        if self.subtract_last:
            self.last = x[:, -1, :].unsqueeze(1)
        else:
            self.mean = torch.mean(x, dim=dim2reduce, keepdim=True).detach()
        self.stdev = torch.sqrt(
            torch.var(x, dim=dim2reduce, keepdim=True, unbiased=False) + self.eps
        ).detach()

    def _normalize(self, x):
        if self.non_norm:
            return x
        if self.subtract_last:
            x = x - self.last
        else:
            x = x - self.mean
        x = x / self.stdev
        if self.affine:
            x = x * self.affine_weight
            x = x + self.affine_bias
        return x

    def _denormalize(self, x):
        if self.non_norm:
            return x
        if self.affine:
            x = x - self.affine_bias
            x = x / (self.affine_weight + self.eps * self.eps)
        x = x * self.stdev
        if self.subtract_last:
            x = x + self.last
        else:
            x = x + self.mean
        return x
    
