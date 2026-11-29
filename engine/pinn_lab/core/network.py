"""Reusable neural network architectures for PINN modules."""

from __future__ import annotations

import torch
import torch.nn as nn


def _make_activation(name: str) -> nn.Module:
    key = name.lower().strip()
    if key == "tanh":
        return nn.Tanh()
    if key == "silu" or key == "swish":
        return nn.SiLU()
    if key == "gelu":
        return nn.GELU()
    if key == "softplus":
        return nn.Softplus()
    if key == "sin":
        return SineActivation()
    raise ValueError(f"Unsupported activation: {name}")


class SineActivation(nn.Module):
    """Sinusoidal activation (SIREN-style), useful for wave/oscillatory PDEs."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x)


class MLP(nn.Module):
    """Fully-connected neural network with Glorot/Xavier initialization.

    Standard PINN backbone: smooth activations (tanh/silu) ensure non-vanishing
    second-order partial derivatives required by PDE residuals.
    """

    def __init__(
        self,
        layer_sizes: list[int],
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        if len(layer_sizes) < 2:
            raise ValueError("layer_sizes must contain at least [in_dim, out_dim].")
        self.layer_sizes = list(layer_sizes)
        self.activation_name = activation

        layers: list[nn.Module] = []
        for idx in range(len(layer_sizes) - 1):
            linear = nn.Linear(layer_sizes[idx], layer_sizes[idx + 1])
            nn.init.xavier_normal_(linear.weight)
            nn.init.zeros_(linear.bias)
            layers.append(linear)
            if idx < len(layer_sizes) - 2:
                layers.append(_make_activation(activation))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
