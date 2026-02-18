"""
download_data.py — Downloads the Microsoft Dogs vs Cats dataset.

Downloads kagglecatsanddogs_5340.zip from Microsoft's CDN,
extracts it, and removes known corrupt images.
"""

import os
import sys
import zipfile
import urllib.request
from pathlib import Path

from PIL import Image
from tqdm import tqdm

DATASET_URL = (
    "https://download.microsoft.com/download/3/E/1/"
    "3E1C3F21-ECDB-4869-8368-6DEBA77B919F/kagglecatsanddogs_5340.zip"
)
DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw"
ZIP_PATH = DATA_DIR / "kagglecatsanddogs_5340.zip"


def download_dataset():
    """Download the dataset zip from Microsoft CDN."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if RAW_DIR.exists() and any(RAW_DIR.rglob("*.jpg")):
        print("[INFO] Raw dataset already exists. Skipping download.")
        return

    if not ZIP_PATH.exists():
        print(f"[INFO] Downloading dataset (~786 MB) ...")
        print(f"       URL: {DATASET_URL}")

        def _progress_hook(block_num, block_size, total_size):
            downloaded = block_num * block_size
            if total_size > 0:
                pct = min(100, downloaded * 100 / total_size)
                mb = downloaded / (1024 * 1024)
                total_mb = total_size / (1024 * 1024)
                sys.stdout.write(
                    f"\r       {mb:.1f} / {total_mb:.1f} MB ({pct:.1f}%)"
                )
                sys.stdout.flush()

        urllib.request.urlretrieve(DATASET_URL, ZIP_PATH, _progress_hook)
        print("\n[INFO] Download complete.")
    else:
        print("[INFO] Zip file already exists. Skipping download.")

    print("[INFO] Extracting dataset ...")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(RAW_DIR)
    print("[INFO] Extraction complete.")


def remove_corrupt_images():
    """Remove images that cannot be opened by PIL."""
    pet_dir = RAW_DIR / "PetImages"
    if not pet_dir.exists():
        print("[WARNING] PetImages directory not found.")
        return

    removed = 0
    all_images = list(pet_dir.rglob("*.jpg"))
    print(f"[INFO] Scanning {len(all_images)} images for corruption ...")

    for img_path in tqdm(all_images, desc="Validating images"):
        try:
            with Image.open(img_path) as im:
                im.verify()
        except Exception:
            img_path.unlink()
            removed += 1

    print(f"[INFO] Removed {removed} corrupt images.")


def run():
    """Main entry point."""
    download_dataset()
    remove_corrupt_images()

    # Print summary
    cat_dir = RAW_DIR / "PetImages" / "Cat"
    dog_dir = RAW_DIR / "PetImages" / "Dog"
    n_cats = len(list(cat_dir.glob("*.jpg"))) if cat_dir.exists() else 0
    n_dogs = len(list(dog_dir.glob("*.jpg"))) if dog_dir.exists() else 0
    print(f"\n[SUMMARY] Available images: {n_cats} cats, {n_dogs} dogs")
    print(f"          Total: {n_cats + n_dogs}")


if __name__ == "__main__":
    run()
