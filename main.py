"""
main.py — Orchestrates the full Dogs vs Cats classification pipeline.

Steps:
  1. Download the Microsoft Dogs vs Cats dataset
  2. Prepare data (select 3000 images, resize, greyscale, split)
  3. Train the CNN model
  4. Evaluate on the validation set
"""

import sys
import time


def main():
    """Run the complete pipeline."""
    print("=" * 60)
    print("  Dogs vs Cats Classification — PyTorch Pipeline")
    print("=" * 60)

    overall_start = time.time()

    # Step 1: Download
    print("\n" + "─" * 60)
    print("  STEP 1: Download Dataset")
    print("─" * 60)
    t = time.time()
    from src.download_data import run as download
    download()
    print(f"  ⏱  Completed in {time.time() - t:.1f}s")

    # Step 2: Prepare Data
    print("\n" + "─" * 60)
    print("  STEP 2: Prepare Data")
    print("─" * 60)
    t = time.time()
    from src.prepare_data import run as prepare
    prepare()
    print(f"  ⏱  Completed in {time.time() - t:.1f}s")

    # Step 3: Train Model
    print("\n" + "─" * 60)
    print("  STEP 3: Train Model")
    print("─" * 60)
    t = time.time()
    from src.train import run as train
    train()
    print(f"  ⏱  Completed in {time.time() - t:.1f}s")

    # Step 4: Evaluate
    print("\n" + "─" * 60)
    print("  STEP 4: Evaluate Model")
    print("─" * 60)
    t = time.time()
    from src.evaluate import run as evaluate
    evaluate()
    print(f"  ⏱  Completed in {time.time() - t:.1f}s")

    # Summary
    total = time.time() - overall_start
    print("\n" + "=" * 60)
    print(f"  Pipeline complete! Total time: {total:.1f}s")
    print("  Outputs saved to: output/")
    print("=" * 60)


if __name__ == "__main__":
    main()
