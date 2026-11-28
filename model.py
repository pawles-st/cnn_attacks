"""ResNet-18 model builder, evaluation, and checkpoint helpers."""

from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

from dataset_loader import NUM_CLASSES


def build_model(dataset_name: str = "cifar10", device: torch.device | None = None) -> nn.Module:
    """Create a ResNet-18 adapted for 32x32 images."""
    num_classes = NUM_CLASSES[dataset_name.lower()]
    model = models.resnet18(weights=None, num_classes=num_classes)
    # Default ResNet-18 shrinks 224x224 inputs by 4x in layer 1; keep 32x32 resolution intact
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model.to(device) if device is not None else model


@torch.no_grad()
def evaluate(model: nn.Module, loader, device: torch.device) -> float:
    """Return classification accuracy in [0, 1] on the given DataLoader."""
    model.eval()
    correct, total = 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        preds = model(images).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return correct / total


def save_checkpoint(model: nn.Module, path: str | Path) -> None:
    """Save model weights to disk, creating parent directories if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def load_checkpoint(
    path: str | Path, dataset_name: str = "cifar10", device: torch.device | None = None
) -> nn.Module:
    """Load saved weights into a fresh ResNet-18 model in eval mode."""
    model = build_model(dataset_name=dataset_name, device=device)
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model
