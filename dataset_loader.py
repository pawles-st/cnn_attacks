"""Dataset loading utilities with images scaled to [0, 1]."""

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

NUM_CLASSES = {"cifar10": 10, "gtsrb": 43}


def get_dataloaders(
    dataset_name: str = "cifar10",
    batch_size: int = 128,
    data_dir: str = "./data",
    num_workers: int = 2,
) -> tuple[DataLoader, DataLoader]:
    """Return (train_loader, test_loader) with pixel values in [0, 1]."""
    name = dataset_name.lower()
    if name not in NUM_CLASSES:
        raise ValueError(f"Unsupported dataset: {dataset_name}. Choose from {list(NUM_CLASSES)}")

    if name == "cifar10":
        train_tf = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),  # [0, 255] -> [0, 1]
        ])
        test_tf = transforms.ToTensor()
        train_ds = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=train_tf)
        test_ds = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=test_tf)
    else:
        base_tf = transforms.Compose([
            transforms.Resize((32, 32)),
            transforms.ToTensor(),  # [0, 255] -> [0, 1]
        ])
        train_ds = datasets.GTSRB(root=data_dir, split="train", download=True, transform=base_tf)
        test_ds = datasets.GTSRB(root=data_dir, split="test", download=True, transform=base_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, test_loader
