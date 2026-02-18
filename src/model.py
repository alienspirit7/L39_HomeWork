"""
model.py — Defines the CNN architecture for Dogs vs Cats classification.

A compact CNN with 3 convolutional blocks designed for 150x150 greyscale
input images. Uses BatchNorm, Dropout, and a sigmoid output for binary
classification.
"""

import torch
import torch.nn as nn


class CatDogCNN(nn.Module):
    """
    CNN for binary classification of cats vs dogs.

    Architecture:
        Input:   1 x 150 x 150  (greyscale)
        Block 1: Conv(1→32)  → BN → ReLU → MaxPool → 32 x 75 x 75
        Block 2: Conv(32→64) → BN → ReLU → MaxPool → 64 x 37 x 37
        Block 3: Conv(64→128)→ BN → ReLU → MaxPool → 128 x 18 x 18
        Flatten: 128 * 18 * 18 = 41472
        FC1:     41472 → 256 → ReLU → Dropout(0.5)
        FC2:     256 → 1 → Sigmoid
    """

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 18 * 18, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def print_model_summary():
    """Print model architecture and parameter counts."""
    model = CatDogCNN()
    print("=" * 60)
    print("CatDogCNN — Model Architecture")
    print("=" * 60)
    print(model)
    print("-" * 60)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters:     {total:,}")
    print(f"Trainable parameters: {trainable:,}")
    print("=" * 60)

    # Quick shape test
    dummy = torch.randn(1, 1, 150, 150)
    out = model(dummy)
    print(f"Input shape:  {dummy.shape}")
    print(f"Output shape: {out.shape}  (value={out.item():.4f})")
    return model


if __name__ == "__main__":
    print_model_summary()
