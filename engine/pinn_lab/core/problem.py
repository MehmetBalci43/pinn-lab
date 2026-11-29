"""Abstract base interface for all PINN Lab research modules."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable
import numpy as np
import torch


class PINNProblem(ABC):
    """Contract that every PDE/paper module implements so `PINNTrainer` stays generic."""

    @abstractmethod
    def parameters(self) -> Iterable[torch.nn.Parameter]:
        """Return all trainable parameters (network weights + inverse physical parameters)."""

    @abstractmethod
    def compute_losses(self) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute weighted total loss and raw unweighted component losses."""

    @abstractmethod
    def current_inverse_params(self) -> dict[str, float]:
        """Return current estimates of inverse parameters in physical units."""

    @abstractmethod
    @torch.no_grad()
    def predict_eval_grid(self) -> np.ndarray:
        """Evaluate predicted field on the standard evaluation grid in physical units."""

    @abstractmethod
    def exact_eval_grid(self) -> np.ndarray:
        """Return exact/reference field on the standard evaluation grid in physical units."""
