"""Person 3: PGD attack implementation and comparison with FGSM."""

import torch
import torch.nn as nn


def pgd_attack(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    eps: float,
    alpha: float = 2 / 255,
    steps: int = 10,
) -> torch.Tensor:
    """Return adversarial examples in [0, 1] generated with multi-step PGD."""
    raise NotImplementedError("TODO: implement PGD attack")
