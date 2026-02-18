# 🐶🐱 Dogs vs Cats Classification — PyTorch

Binary image classification of **dogs vs cats** using a Convolutional Neural Network (CNN) built with **PyTorch**. The project uses the [Microsoft Dogs vs Cats dataset](https://www.microsoft.com/en-us/download/details.aspx?id=54765) (originally from the Asirra project), selecting **3000 random images** and converting them to **150×150 greyscale**.

---

## 📋 Table of Contents

1. [Dataset](#dataset)
2. [Data Pipeline](#data-pipeline)
3. [Model Architecture](#model-architecture)
4. [Training Process](#training-process)
5. [Evaluation & Results](#evaluation--results)
6. [Project Structure](#project-structure)
7. [Setup & Installation](#setup--installation)
8. [Usage](#usage)
9. [Output Files](#output-files)

---

## 📦 Dataset

The **Microsoft Cats and Dogs dataset** contains ~25,000 labelled photographs of cats and dogs. It was created by Microsoft Research as part of the [Asirra (Animal Species Image Recognition for Restricting Access)](https://www.microsoft.com/en-us/download/details.aspx?id=54765) project.

| Property | Value |
|---|---|
| **Source** | Microsoft Research (Asirra) |
| **Total images** | ~25,000 |
| **Selected for project** | 3,000 (random) |
| **Categories** | 2 — Dogs, Cats |
| **Image format** | JPEG |
| **Download size** | ~786 MB |

The dataset is automatically downloaded from Microsoft's CDN during the first run — no Kaggle account required.

### Why Greyscale?

Converting to greyscale reduces each image from 3 channels (RGB) to 1 channel, which:
- **Reduces model complexity** — fewer parameters to learn
- **Speeds up training** — 3× less data per image
- **Forces the model** to learn shape/texture features rather than relying on color cues

---

## 🔄 Data Pipeline

The data pipeline handles downloading, cleaning, selecting, transforming, and splitting the images:

![Data Pipeline](output/data_pipeline.png)

### Step-by-step breakdown:

### Step 1 — Download & Clean
`src/download_data.py` downloads the zip file from Microsoft's CDN and extracts it. It then scans all images and **removes corrupt files** (the dataset contains several known zero-byte and broken images).

### Step 2 — Random Selection
`src/prepare_data.py` collects all valid images and randomly selects **1500 cats** and **1500 dogs** (total: 3000) using a fixed random seed (`42`) for reproducibility.

### Step 3 — Train/Validation Split

| Split | Dogs | Cats | Total |
|---|---|---|---|
| **Training** | 1,000 | 1,000 | 2,000 |
| **Validation** | 500 | 500 | 1,000 |
| **Total** | 1,500 | 1,500 | **3,000** |

### Step 4 — Transform
Each image is:
1. **Resized** to 150×150 pixels (using Lanczos resampling)
2. **Converted** to greyscale (single channel)
3. **Saved** as JPEG to the appropriate split directory

The resulting folder structure:
```
data/
├── train/
│   ├── cats/    (1000 images)
│   └── dogs/    (1000 images)
└── val/
    ├── cats/    (500 images)
    └── dogs/    (500 images)
```

---

## 🧠 Model Architecture

We use a custom CNN (`CatDogCNN`) designed for 150×150 greyscale input:

![CNN Architecture](output/cnn_architecture.png)

### Architecture details:

| Layer | Operation | Output Shape |
|---|---|---|
| **Input** | Greyscale image | 1 × 150 × 150 |
| **Block 1** | Conv2d(1→32, 3×3) → BatchNorm → ReLU → MaxPool(2×2) | 32 × 75 × 75 |
| **Block 2** | Conv2d(32→64, 3×3) → BatchNorm → ReLU → MaxPool(2×2) | 64 × 37 × 37 |
| **Block 3** | Conv2d(64→128, 3×3) → BatchNorm → ReLU → MaxPool(2×2) | 128 × 18 × 18 |
| **Flatten** | Reshape | 41,472 |
| **FC1** | Linear(41472→256) → ReLU → Dropout(0.5) | 256 |
| **FC2** | Linear(256→1) → Sigmoid | 1 |

### Dimension Summary

| Stage | Shape | What's happening |
|---|---|---|
| **Input** | `1 × 150 × 150` | Greyscale image |
| **After Block 1** | `32 × 75 × 75` | Low-level features (edges, textures) |
| **After Block 2** | `64 × 37 × 37` | Mid-level features (patterns, shapes) |
| **After Block 3** | `128 × 18 × 18` | High-level features (ears, snouts, etc.) |
| **Flatten** | `41,472` | Vector representation |
| **FC1** | `256` | Compressed decision features |
| **Output** | `1` | Probability of "dog" |

> **Pattern**: each block **doubles the channels** (32→64→128) while **halving the spatial size** (150→75→37→18). This is the classic CNN design — trade spatial resolution for richer feature depth.

### Key design choices:

- **BatchNorm** after each convolution — stabilizes and accelerates training
- **MaxPool(2×2)** — progressively reduces spatial dimensions while preserving important features
- **Dropout(0.5)** in the classifier — prevents overfitting on the relatively small dataset
- **Sigmoid output** — produces a probability ∈ [0, 1] for binary classification (0 = cat, 1 = dog)
- **Binary Cross-Entropy (BCE) loss** — standard loss function for binary classification

---

## 🏋️ Training Process

Training is handled by `src/train.py` with the following hyperparameters:

| Parameter | Value |
|---|---|
| **Optimizer** | Adam |
| **Learning rate** | 0.001 |
| **Batch size** | 32 |
| **Epochs** | 20 |
| **Loss function** | Binary Cross-Entropy (BCE) |
| **Device** | MPS (Apple Silicon) / CUDA / CPU |

### Data augmentation at load time:

During training, images are loaded via PyTorch's `ImageFolder` with these transforms:
1. `Grayscale(1)` — ensure single channel
2. `Resize(150, 150)` — consistent sizing
3. `ToTensor()` — convert to float tensor [0, 1]
4. `Normalize(mean=0.5, std=0.5)` — normalize to [-1, 1]

### Training curves:

After training completes, loss and accuracy curves are saved automatically:

![Training Curves](output/training_curves.png)

The plot shows train vs validation **loss** (left) and **accuracy** (right) across all epochs. Watch for the gap between train and validation curves — a large gap indicates overfitting.

---

## 📊 Evaluation & Results

After training, `src/evaluate.py` evaluates the model on the **1000 validation images** and generates:

### Confusion Matrix

![Confusion Matrix](output/confusion_matrix.png)

The confusion matrix shows the counts of:
- **True Positives** (correctly predicted dogs)
- **True Negatives** (correctly predicted cats)
- **False Positives** (cats predicted as dogs)
- **False Negatives** (dogs predicted as cats)

### Sample Predictions

![Sample Predictions](output/sample_predictions.png)

A 4×4 grid of randomly sampled validation images with:
- **Green title** = correct prediction
- **Red title** = incorrect prediction
- Each title shows the predicted class, probability, and true label

### Classification Report

A text report with **precision**, **recall**, and **F1-score** for each class is saved to `output/classification_report.txt`.

---

## 📁 Project Structure

```
L39_HomeWork/
├── main.py                # Pipeline orchestrator (runs all steps)
├── src/
│   ├── __init__.py
│   ├── download_data.py   # Step 1: Download & clean dataset
│   ├── prepare_data.py    # Step 2: Select, split, resize, greyscale
│   ├── model.py           # CNN architecture definition
│   ├── train.py           # Training loop with curve plotting
│   └── evaluate.py        # Validation metrics & visualizations
├── data/                  # Downloaded & prepared images (gitignored)
├── output/                # Generated plots & model (tracked in git)
│   ├── cnn_architecture.png
│   ├── data_pipeline.png
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   ├── sample_predictions.png
│   ├── classification_report.txt
│   └── model.pth          # (gitignored, ~42 MB)
├── requirements.txt
├── .gitignore
├── venv/                  # Virtual environment (gitignored)
└── README.md
```

All Python scripts are **under 150 lines** each.

---

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.9+
- ~1 GB free disk space (dataset + model)

### 1. Clone the repository
```bash
git clone <repository-url>
cd L39_HomeWork
```

### 2. Create virtual environment
```bash
python3 -m venv venv
source venv/bin/activate  # macOS/Linux
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

The `requirements.txt` includes:
| Package | Purpose |
|---|---|
| `torch` | Deep learning framework |
| `torchvision` | Image loading & transforms |
| `matplotlib` | Training curves & plots |
| `seaborn` | Confusion matrix heatmap |
| `scikit-learn` | Metrics (precision, recall, F1) |
| `Pillow` | Image preprocessing |
| `numpy` | Numerical operations |
| `tqdm` | Progress bars |

---

## 🚀 Usage

### Run the full pipeline
```bash
source venv/bin/activate
python main.py
```

This executes all 4 steps in sequence. Here is the actual terminal output from a full run:

```
============================================================
  Dogs vs Cats Classification — PyTorch Pipeline
============================================================

────────────────────────────────────────────────────────────
  STEP 1: Download Dataset
────────────────────────────────────────────────────────────
[INFO] Downloading dataset (~786 MB) ...
       URL: https://download.microsoft.com/download/3/E/1/3E1C3F21-ECDB-4869-8368-6DEBA77B919F/kagglecatsanddogs_5340.zip
       786.7 / 786.7 MB (100.0%)
[INFO] Download complete.
[INFO] Extracting dataset ...
[INFO] Extraction complete.
[INFO] Scanning 25000 images for corruption ...
Validating images: 100%|████████████████████████████| 25000/25000 [00:02<00:00, 9885.78it/s]
[INFO] Removed 2 corrupt images.

[SUMMARY] Available images: 12499 cats, 12499 dogs
          Total: 24998
  ⏱  Completed in 57.5s

────────────────────────────────────────────────────────────
  STEP 2: Prepare Data
────────────────────────────────────────────────────────────
[INFO] Collecting valid cat images ...
       Found 12499 valid cat images
[INFO] Collecting valid dog images ...
       Found 12499 valid dog images

[INFO] Processing images (resize 150x150, greyscale) ...
  → data/train/cats: 100%|██████████████████████████| 1000/1000 [00:00<00:00, 1034.16it/s]
  → data/train/dogs: 100%|██████████████████████████| 1000/1000 [00:00<00:00, 1166.78it/s]
  → data/val/cats:   100%|██████████████████████████|  500/500  [00:00<00:00, 1067.91it/s]
  → data/val/dogs:   100%|██████████████████████████|  500/500  [00:00<00:00, 1126.54it/s]

[SUMMARY]
  Training:   1000 cats + 1000 dogs = 2000
  Validation: 500 cats + 500 dogs = 1000
  Total:      3000 images
  Saved summary → data/data_summary.json
  ⏱  Completed in 13.1s

────────────────────────────────────────────────────────────
  STEP 3: Train Model
────────────────────────────────────────────────────────────
[INFO] Device: mps
[INFO] Classes: ['cats', 'dogs'] → {'cats': 0, 'dogs': 1}
       Train: 2000, Val: 1000
  Epoch  1/20 — Train: loss=20.0116 acc=0.5310 | Val: loss=2.2179 acc=0.5580
  Epoch  2/20 — Train: loss=1.7038  acc=0.5430 | Val: loss=0.6780 acc=0.5070
  Epoch  3/20 — Train: loss=0.6651  acc=0.5685 | Val: loss=0.6636 acc=0.6360
  Epoch  4/20 — Train: loss=0.6570  acc=0.6145 | Val: loss=0.6471 acc=0.6410
  Epoch  5/20 — Train: loss=0.6431  acc=0.6425 | Val: loss=0.6369 acc=0.6560
  Epoch  6/20 — Train: loss=0.6101  acc=0.6695 | Val: loss=0.6431 acc=0.6340
  Epoch  7/20 — Train: loss=0.6035  acc=0.6655 | Val: loss=0.6579 acc=0.6390
  Epoch  8/20 — Train: loss=0.5701  acc=0.7100 | Val: loss=0.6276 acc=0.6690
  Epoch  9/20 — Train: loss=0.5706  acc=0.7045 | Val: loss=0.6095 acc=0.6830
  Epoch 10/20 — Train: loss=0.5556  acc=0.7095 | Val: loss=0.6199 acc=0.6670
  Epoch 11/20 — Train: loss=0.5335  acc=0.7155 | Val: loss=0.5844 acc=0.7110
  Epoch 12/20 — Train: loss=0.4991  acc=0.7475 | Val: loss=0.5752 acc=0.7210
  Epoch 13/20 — Train: loss=0.4637  acc=0.7780 | Val: loss=0.5902 acc=0.6910
  Epoch 14/20 — Train: loss=0.4502  acc=0.7855 | Val: loss=0.6318 acc=0.6960
  Epoch 15/20 — Train: loss=0.4469  acc=0.7745 | Val: loss=0.5716 acc=0.7210
  Epoch 16/20 — Train: loss=0.4003  acc=0.8070 | Val: loss=0.6285 acc=0.7060
  Epoch 17/20 — Train: loss=0.3967  acc=0.8005 | Val: loss=0.5904 acc=0.7140
  Epoch 18/20 — Train: loss=0.3599  acc=0.8380 | Val: loss=0.6132 acc=0.7320
  Epoch 19/20 — Train: loss=0.3253  acc=0.8415 | Val: loss=0.8340 acc=0.7150
  Epoch 20/20 — Train: loss=0.2977  acc=0.8560 | Val: loss=0.7042 acc=0.7240

[INFO] Training finished in 61.3s
[INFO] Model saved → output/model.pth
[INFO] Training curves saved → output/training_curves.png
  ⏱  Completed in 65.8s

────────────────────────────────────────────────────────────
  STEP 4: Evaluate Model
────────────────────────────────────────────────────────────
[INFO] Device: mps
[INFO] Validation set: 1000 images
       Classes: ['cats', 'dogs']

              precision    recall  f1-score   support

        cats       0.75      0.68      0.71       500
        dogs       0.70      0.77      0.74       500

    accuracy                           0.72      1000
   macro avg       0.73      0.72      0.72      1000
weighted avg       0.73      0.72      0.72      1000

[INFO] Classification report saved → output/classification_report.txt
[INFO] Confusion matrix saved → output/confusion_matrix.png
[INFO] Sample predictions saved → output/sample_predictions.png

[RESULT] Validation accuracy: 0.7240 (72.4%)
  ⏱  Completed in 18.5s

============================================================
  Pipeline complete! Total time: 154.9s
  Outputs saved to: output/
============================================================
```

### ⏱ Run Time Breakdown

Measured on Apple Silicon (MPS backend):

| Step | Description | Time |
|---|---|---|
| **Step 1** | Download & extract dataset (~786 MB) | 57.5s |
| **Step 2** | Prepare 3000 images (resize, greyscale, split) | 13.1s |
| **Step 3** | Train CNN for 20 epochs | 65.8s |
| **Step 4** | Evaluate on validation set | 18.5s |
| **Total** | Full pipeline end-to-end | **154.9s** |

> **Note**: Step 1 time is dominated by the network download. On subsequent runs (data already present), it completes in <1s.

### Run individual steps
```bash
python -m src.download_data   # Step 1 only
python -m src.prepare_data    # Step 2 only
python -m src.train           # Step 3 only
python -m src.evaluate        # Step 4 only
```

---

## 📂 Output Files

| File | Description |
|---|---|
| `output/model.pth` | Trained model weights |
| `output/training_curves.png` | Loss & accuracy over epochs |
| `output/confusion_matrix.png` | Confusion matrix heatmap |
| `output/sample_predictions.png` | 4×4 grid of predictions |
| `output/classification_report.txt` | Precision, recall, F1 scores |
| `output/cnn_architecture.png` | CNN architecture diagram |
| `output/data_pipeline.png` | Data pipeline infographic |
