"""
evaluate.py — Evaluates the trained model on the validation set.

Generates confusion matrix, sample prediction grid, and a text
classification report with precision, recall, and F1 scores.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (classification_report, confusion_matrix)
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.model import CatDogCNN

VAL_DIR = Path("data/val")
OUTPUT_DIR = Path("output")
MODEL_PATH = OUTPUT_DIR / "model.pth"
CM_PATH = OUTPUT_DIR / "confusion_matrix.png"
SAMPLES_PATH = OUTPUT_DIR / "sample_predictions.png"
REPORT_PATH = OUTPUT_DIR / "classification_report.txt"
CLASS_NAMES = ["cats", "dogs"]


def load_model(device):
    """Load the trained model from disk."""
    model = CatDogCNN().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device,
                                     weights_only=True))
    model.eval()
    return model


def get_predictions(model, loader, device):
    """Run inference on entire validation set."""
    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images).squeeze(1)
            probs = outputs.cpu().numpy()
            preds = (outputs > 0.5).float().cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
            all_probs.extend(probs)
    return np.array(all_labels), np.array(all_preds), np.array(all_probs)


def plot_confusion_matrix(labels, preds):
    """Generate and save confusion matrix heatmap."""
    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    ax.set_title("Confusion Matrix", fontsize=16, fontweight="bold")
    ax.set_xlabel("Predicted", fontsize=13)
    ax.set_ylabel("Actual", fontsize=13)
    plt.tight_layout()
    plt.savefig(CM_PATH, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Confusion matrix saved → {CM_PATH}")


def plot_sample_predictions(dataset, model, device):
    """Show a 4x4 grid of sample predictions."""
    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    indices = np.random.choice(len(dataset), 16, replace=False)

    for ax, idx in zip(axes.flatten(), indices):
        img, label = dataset[idx]
        with torch.no_grad():
            prob = model(img.unsqueeze(0).to(device)).item()
        pred = 1 if prob > 0.5 else 0
        # Denormalize for display
        img_np = img.squeeze().cpu().numpy() * 0.5 + 0.5
        color = "green" if pred == label else "red"
        ax.imshow(img_np, cmap="gray")
        ax.set_title(
            f"Pred: {CLASS_NAMES[pred]} ({prob:.2f})\n"
            f"True: {CLASS_NAMES[label]}",
            fontsize=10, color=color, fontweight="bold"
        )
        ax.axis("off")

    plt.suptitle("Sample Predictions (green=correct, red=wrong)",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(SAMPLES_PATH, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Sample predictions saved → {SAMPLES_PATH}")


def run():
    """Main evaluation entry point."""
    device = torch.device("mps" if torch.backends.mps.is_available()
                          else "cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((150, 150)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    val_ds = datasets.ImageFolder(str(VAL_DIR), transform=transform)
    val_dl = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
    print(f"[INFO] Validation set: {len(val_ds)} images")
    print(f"       Classes: {val_ds.classes}")

    model = load_model(device)
    labels, preds, probs = get_predictions(model, val_dl, device)

    # Classification report
    report = classification_report(labels, preds,
                                   target_names=CLASS_NAMES)
    print(f"\n{report}")
    REPORT_PATH.write_text(report)
    print(f"[INFO] Classification report saved → {REPORT_PATH}")

    # Visualizations
    plot_confusion_matrix(labels, preds)
    plot_sample_predictions(val_ds, model, device)

    acc = (preds == labels).mean()
    print(f"\n[RESULT] Validation accuracy: {acc:.4f} ({acc*100:.1f}%)")


if __name__ == "__main__":
    run()
