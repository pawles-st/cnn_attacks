"""Person 2: FGSM attack implementation and epsilon experiments."""

import torch
import torch.nn as nn


def fgsm_attack(
    model: nn.Module, images: torch.Tensor, labels: torch.Tensor, eps: float
) -> torch.Tensor:
    """Return adversarial examples in [0, 1] generated with 1-step FGSM."""
    raise NotImplementedError("TODO: implement FGSM attack")
