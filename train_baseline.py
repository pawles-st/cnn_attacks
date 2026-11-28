"""Train the clean baseline CNN and save its checkpoint."""

import argparse
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn

from dataset_loader import get_dataloaders
from model import build_model, evaluate, save_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="cifar10", choices=["cifar10", "gtsrb"])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--checkpoint", default="checkpoints/baseline.pth")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, test_loader = get_dataloaders(args.dataset, batch_size=args.batch_size)
    model = build_model(args.dataset, device=device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * labels.size(0)

        train_loss = running_loss / len(train_loader.dataset)
        test_acc = evaluate(model, test_loader, device)
        print(f"Epoch {epoch:02d}/{args.epochs} | loss={train_loss:.4f} | test_acc={test_acc:.4f}")
        history.append({"epoch": epoch, "train_loss": train_loss, "test_acc": test_acc})

    save_checkpoint(model, args.checkpoint)
    Path("metryki").mkdir(exist_ok=True)
    pd.DataFrame(history).to_csv("metryki/baseline.csv", index=False)
    print(f"Saved model to {args.checkpoint} and metrics to metryki/baseline.csv")


if __name__ == "__main__":
    main()
