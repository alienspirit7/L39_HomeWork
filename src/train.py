"""
train.py — Trains the CatDogCNN model on the prepared dataset.

Uses PyTorch DataLoaders with ImageFolder, trains for a configurable
number of epochs, and saves training curves + model weights.
"""

import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.model import CatDogCNN

TRAIN_DIR = Path("data/train")
VAL_DIR = Path("data/val")
OUTPUT_DIR = Path("output")
MODEL_PATH = OUTPUT_DIR / "model.pth"
CURVES_PATH = OUTPUT_DIR / "training_curves.png"

BATCH_SIZE = 32
EPOCHS = 20
LR = 0.001


def get_dataloaders():
    """Create train and validation DataLoaders."""
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((150, 150)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    train_ds = datasets.ImageFolder(str(TRAIN_DIR), transform=transform)
    val_ds = datasets.ImageFolder(str(VAL_DIR), transform=transform)
    train_dl = DataLoader(train_ds, BATCH_SIZE, shuffle=True, num_workers=0)
    val_dl = DataLoader(val_ds, BATCH_SIZE, shuffle=False, num_workers=0)
    print(f"[INFO] Classes: {train_ds.classes} → {train_ds.class_to_idx}")
    print(f"       Train: {len(train_ds)}, Val: {len(val_ds)}")
    return train_dl, val_dl, train_ds.class_to_idx


def train_one_epoch(model, loader, criterion, optimizer, device):
    """Train for one epoch, returns (loss, accuracy)."""
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.float().to(device)
        optimizer.zero_grad()
        outputs = model(images).squeeze(1)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        preds = (outputs > 0.5).float()
        correct += (preds == labels).sum().item()
        total += images.size(0)
    return total_loss / total, correct / total


def evaluate(model, loader, criterion, device):
    """Evaluate on validation set, returns (loss, accuracy)."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.float().to(device)
            outputs = model(images).squeeze(1)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            preds = (outputs > 0.5).float()
            correct += (preds == labels).sum().item()
            total += images.size(0)
    return total_loss / total, correct / total


def plot_curves(history):
    """Save training/validation curves plot."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    epochs = range(1, len(history["train_loss"]) + 1)

    ax1.plot(epochs, history["train_loss"], "b-o", label="Train Loss")
    ax1.plot(epochs, history["val_loss"], "r-o", label="Val Loss")
    ax1.set_title("Loss Over Epochs", fontsize=14, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, history["train_acc"], "b-o", label="Train Acc")
    ax2.plot(epochs, history["val_acc"], "r-o", label="Val Acc")
    ax2.set_title("Accuracy Over Epochs", fontsize=14, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(CURVES_PATH, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Training curves saved → {CURVES_PATH}")


def run():
    """Main training entry point."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available()
                          else "cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    train_dl, val_dl, class_map = get_dataloaders()
    model = CatDogCNN().to(device)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    history = {"train_loss": [], "val_loss": [],
               "train_acc": [], "val_acc": []}
    start = time.time()

    for epoch in range(1, EPOCHS + 1):
        tl, ta = train_one_epoch(model, train_dl, criterion, optimizer, device)
        vl, va = evaluate(model, val_dl, criterion, device)
        history["train_loss"].append(tl)
        history["train_acc"].append(ta)
        history["val_loss"].append(vl)
        history["val_acc"].append(va)
        print(f"  Epoch {epoch:2d}/{EPOCHS} — "
              f"Train: loss={tl:.4f} acc={ta:.4f} | "
              f"Val: loss={vl:.4f} acc={va:.4f}")

    elapsed = time.time() - start
    print(f"\n[INFO] Training finished in {elapsed:.1f}s")
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"[INFO] Model saved → {MODEL_PATH}")
    plot_curves(history)
    return history


if __name__ == "__main__":
    run()
