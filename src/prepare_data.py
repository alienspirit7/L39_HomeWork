"""
prepare_data.py — Selects 3000 random images and prepares train/val splits.

Picks 1500 cat + 1500 dog images randomly, resizes to 150x150 greyscale,
and splits into training (1000 dogs, 1000 cats) and validation (500+500).
"""

import json
import random
import shutil
from pathlib import Path

from PIL import Image
from tqdm import tqdm

SEED = 42
IMG_SIZE = (150, 150)
RAW_DIR = Path("data/raw/PetImages")
TRAIN_DIR = Path("data/train")
VAL_DIR = Path("data/val")
SUMMARY_PATH = Path("data/data_summary.json")


def collect_valid_images(category_dir):
    """Collect paths of valid JPEG images in a directory."""
    valid = []
    for p in sorted(category_dir.glob("*.jpg")):
        try:
            with Image.open(p) as im:
                im.load()
            valid.append(p)
        except Exception:
            continue
    return valid


def process_and_save(src_paths, dst_dir):
    """Resize images to 150x150 greyscale and save to dst_dir."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for i, src in enumerate(tqdm(src_paths, desc=f"  → {dst_dir}")):
        try:
            with Image.open(src) as im:
                im = im.convert("L").resize(IMG_SIZE, Image.LANCZOS)
                dst = dst_dir / f"{i:04d}.jpg"
                im.save(dst, "JPEG")
                saved.append(str(dst))
        except Exception as e:
            print(f"  [SKIP] {src.name}: {e}")
    return saved


def run():
    """Main entry point."""
    random.seed(SEED)

    # Validate raw dirs exist
    cat_dir = RAW_DIR / "Cat"
    dog_dir = RAW_DIR / "Dog"
    if not cat_dir.exists() or not dog_dir.exists():
        raise FileNotFoundError(
            f"Raw data not found at {RAW_DIR}. Run download_data.py first."
        )

    print("[INFO] Collecting valid cat images ...")
    cat_images = collect_valid_images(cat_dir)
    print(f"       Found {len(cat_images)} valid cat images")

    print("[INFO] Collecting valid dog images ...")
    dog_images = collect_valid_images(dog_dir)
    print(f"       Found {len(dog_images)} valid dog images")

    # Random selection
    random.shuffle(cat_images)
    random.shuffle(dog_images)
    selected_cats = cat_images[:1500]
    selected_dogs = dog_images[:1500]

    # Split: 1000 train + 500 val for each
    train_cats = selected_cats[:1000]
    val_cats = selected_cats[1000:1500]
    train_dogs = selected_dogs[:1000]
    val_dogs = selected_dogs[1000:1500]

    # Clean old prepared data
    for d in [TRAIN_DIR, VAL_DIR]:
        if d.exists():
            shutil.rmtree(d)

    print("\n[INFO] Processing images (resize 150x150, greyscale) ...")
    tc = process_and_save(train_cats, TRAIN_DIR / "cats")
    td = process_and_save(train_dogs, TRAIN_DIR / "dogs")
    vc = process_and_save(val_cats, VAL_DIR / "cats")
    vd = process_and_save(val_dogs, VAL_DIR / "dogs")

    # Save summary
    summary = {
        "image_size": list(IMG_SIZE),
        "color_mode": "greyscale",
        "train_cats": len(tc),
        "train_dogs": len(td),
        "val_cats": len(vc),
        "val_dogs": len(vd),
        "total": len(tc) + len(td) + len(vc) + len(vd),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))

    print(f"\n[SUMMARY]")
    print(f"  Training:   {len(tc)} cats + {len(td)} dogs = {len(tc)+len(td)}")
    print(f"  Validation: {len(vc)} cats + {len(vd)} dogs = {len(vc)+len(vd)}")
    print(f"  Total:      {summary['total']} images")
    print(f"  Saved summary → {SUMMARY_PATH}")


if __name__ == "__main__":
    run()
