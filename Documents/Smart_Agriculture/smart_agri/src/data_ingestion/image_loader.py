"""
image_loader.py
────────────────────────────────────────────────────────────────
Generates synthetic labelled crop images for CNN training.

Classes:
  • healthy  – uniform green patches
  • stressed – yellowing / brown tones
  • pest     – dark spots on leaves

Output:
  data/images/{healthy,stressed,pest}/*.jpg   (N_PER_CLASS images each)

Run:
    python -m src.data_ingestion.image_loader
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from loguru import logger

# ── Paths ────────────────────────────────────────────────────
ROOT      = Path(__file__).resolve().parents[2]
IMG_DIR   = ROOT / "data" / "images"
N_PER_CLASS = 200          # images per class
IMG_SIZE    = (224, 224)   # EfficientNet-B0 input size
SEED        = 42

rng = np.random.default_rng(SEED)


# ── Image generators ──────────────────────────────────────────

def _make_healthy_image() -> Image.Image:
    """Rich green leaf texture with slight variation."""
    r = int(rng.integers(20, 60))
    g = int(rng.integers(120, 200))
    b = int(rng.integers(20, 70))
    base = np.full((*IMG_SIZE, 3), [r, g, b], dtype=np.uint8)
    noise = rng.integers(-25, 25, size=(*IMG_SIZE, 3))
    img_arr = np.clip(base + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(img_arr, "RGB")
    img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0, 1.2)))
    return img


def _make_stressed_image() -> Image.Image:
    """Yellow-brown patches indicating drought / nutrient stress."""
    r = int(rng.integers(160, 220))
    g = int(rng.integers(140, 200))
    b = int(rng.integers(20, 60))
    base = np.full((*IMG_SIZE, 3), [r, g, b], dtype=np.uint8)
    noise = rng.integers(-30, 30, size=(*IMG_SIZE, 3))
    img_arr = np.clip(base + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(img_arr, "RGB")

    # Add necrotic blotches
    draw = ImageDraw.Draw(img)
    for _ in range(int(rng.integers(5, 15))):
        x0 = int(rng.integers(0, IMG_SIZE[0]))
        y0 = int(rng.integers(0, IMG_SIZE[1]))
        x1 = x0 + int(rng.integers(15, 45))
        y1 = y0 + int(rng.integers(10, 35))
        fill = (
            int(rng.integers(100, 150)),
            int(rng.integers(80, 120)),
            int(rng.integers(10, 40)),
        )
        draw.ellipse([x0, y0, x1, y1], fill=fill)
    return img


def _make_pest_image() -> Image.Image:
    """Green base with dark insect damage spots."""
    r = int(rng.integers(30, 80))
    g = int(rng.integers(100, 180))
    b = int(rng.integers(20, 60))
    base = np.full((*IMG_SIZE, 3), [r, g, b], dtype=np.uint8)
    noise = rng.integers(-20, 20, size=(*IMG_SIZE, 3))
    img_arr = np.clip(base + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(img_arr, "RGB")

    draw = ImageDraw.Draw(img)
    # Small dark bite marks
    for _ in range(int(rng.integers(20, 50))):
        x0 = int(rng.integers(0, IMG_SIZE[0]))
        y0 = int(rng.integers(0, IMG_SIZE[1]))
        r_spot = int(rng.integers(3, 12))
        fill = (
            int(rng.integers(20, 60)),
            int(rng.integers(15, 45)),
            int(rng.integers(5, 20)),
        )
        draw.ellipse([x0, y0, x0 + r_spot, y0 + r_spot], fill=fill)

    # Webbing lines for spider mites
    for _ in range(int(rng.integers(3, 8))):
        x0, y0 = int(rng.integers(0, IMG_SIZE[0])), int(rng.integers(0, IMG_SIZE[1]))
        x1, y1 = int(rng.integers(0, IMG_SIZE[0])), int(rng.integers(0, IMG_SIZE[1]))
        draw.line([x0, y0, x1, y1], fill=(200, 200, 200), width=1)
    return img


GENERATORS = {
    "healthy":  _make_healthy_image,
    "stressed": _make_stressed_image,
    "pest":     _make_pest_image,
}


def generate_images(n_per_class: int = N_PER_CLASS) -> None:
    """Generate synthetic crop images for all three classes."""
    for label, gen_fn in GENERATORS.items():
        out_dir = IMG_DIR / label
        out_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"  Generating {n_per_class} '{label}' images …")
        for idx in range(n_per_class):
            img = gen_fn()
            img.save(out_dir / f"{label}_{idx:04d}.jpg", quality=90)
        logger.success(f"  {label}: {n_per_class} images → {out_dir}")


def load_image_dataset(img_dir: Path | None = None) -> list[tuple[Path, str]]:
    """
    Return list of (image_path, label) tuples from the images directory.
    Useful for PyTorch Dataset construction.
    """
    base = img_dir or IMG_DIR
    dataset: list[tuple[Path, str]] = []
    for label in ["healthy", "stressed", "pest"]:
        folder = base / label
        if not folder.exists():
            logger.warning(f"Image folder not found: {folder}")
            continue
        for img_path in sorted(folder.glob("*.jpg")):
            dataset.append((img_path, label))
    logger.info(f"Loaded {len(dataset)} image paths from {base}")
    return dataset


def main() -> None:
    generate_images()
    dataset = load_image_dataset()
    logger.success(f"Total images available: {len(dataset)}")


if __name__ == "__main__":
    main()
