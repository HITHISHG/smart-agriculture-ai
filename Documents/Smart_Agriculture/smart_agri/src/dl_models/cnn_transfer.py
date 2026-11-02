"""
src/dl_models/cnn_transfer.py
────────────────────────────────────────────────────────────────
Phase 2 – CNN Transfer Learning for Crop Image Classification

Architecture:
  EfficientNet-B0 (pretrained on ImageNet)
    → Freeze all layers except last 10
    → Replace classifier head:
        AdaptiveAvgPool2d
        → Dropout(0.4)
        → Linear(1280, 256)
        → BatchNorm1d(256)
        → GELU
        → Dropout(0.3)
        → Linear(256, 3)   [healthy | stressed | pest]

Training:
  • Mixed precision (autocast)
  • OneCycleLR scheduler
  • Early stopping (patience=7)
  • Checkpoint: models/checkpoints/cnn_best.pt

Run:
    python -m src.dl_models.cnn_transfer
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, random_split
from torch.cuda.amp import GradScaler, autocast
from torchvision import models, transforms
from PIL import Image
from loguru import logger
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix
)

ROOT     = Path(__file__).resolve().parents[2]
IMG_DIR  = ROOT / "data" / "images"
CKPT_DIR = ROOT / "models" / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASSES    = ["healthy", "stressed", "pest"]
N_CLASSES  = len(CLASSES)
IMG_SIZE   = 224
BATCH_SIZE = 32
EPOCHS     = 30
LR         = 1e-4
PATIENCE   = 7
FINE_TUNE_LAYERS = 10


# ── Dataset ───────────────────────────────────────────────────

class CropImageDataset(Dataset):
    """Loads labelled crop images from data/images/{class}/."""

    TRAIN_TRANSFORMS = transforms.Compose([
        transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
        transforms.RandomCrop(IMG_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
        transforms.RandomRotation(20),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std= [0.229, 0.224, 0.225]),
    ])

    EVAL_TRANSFORMS = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std= [0.229, 0.224, 0.225]),
    ])

    def __init__(
        self,
        img_dir:   Path = IMG_DIR,
        mode:      str  = "train",      # 'train' or 'eval'
        classes:   list[str] = CLASSES,
    ) -> None:
        self.mode    = mode
        self.classes = classes
        self.label2idx = {c: i for i, c in enumerate(classes)}
        self.transform = self.TRAIN_TRANSFORMS if mode == "train" else self.EVAL_TRANSFORMS
        self.samples: list[tuple[Path, int]] = []

        for label in classes:
            folder = img_dir / label
            if not folder.exists():
                logger.warning(f"Image folder not found: {folder}  – generating now")
                from src.data_ingestion.image_loader import generate_images
                generate_images()
            for p in sorted(folder.glob("*.jpg")):
                self.samples.append((p, self.label2idx[label]))

        if not self.samples:
            raise RuntimeError(
                f"No images found in {img_dir}.\n"
                "Run: python -m src.data_ingestion.image_loader"
            )
        logger.info(f"CropImageDataset ({mode}): {len(self.samples)} images")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label


# ── Model ─────────────────────────────────────────────────────

def build_efficientnet(
    n_classes:        int  = N_CLASSES,
    fine_tune_layers: int  = FINE_TUNE_LAYERS,
    pretrained:       bool = True,
) -> nn.Module:
    """
    EfficientNet-B0 with custom head.
    Freezes all layers, then unfreezes the last `fine_tune_layers`.
    """
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model   = models.efficientnet_b0(weights=weights)

    # Freeze all
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze last N layers of the feature extractor
    all_layers = list(model.features)
    for layer in all_layers[-fine_tune_layers:]:
        for param in layer.parameters():
            param.requires_grad = True

    # Replace classifier head
    in_features = model.classifier[1].in_features   # 1280
    model.classifier = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(in_features, 256),
        nn.BatchNorm1d(256),
        nn.GELU(),
        nn.Dropout(0.3),
        nn.Linear(256, n_classes),
    )
    # Unfreeze the new head
    for param in model.classifier.parameters():
        param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    logger.info(f"EfficientNet-B0  trainable={trainable:,} / total={total:,}")
    return model


# ── Training ──────────────────────────────────────────────────

def train_cnn(
    img_dir:          Path = IMG_DIR,
    epochs:           int  = EPOCHS,
    batch_size:       int  = BATCH_SIZE,
    lr:               float= LR,
    patience:         int  = PATIENCE,
    fine_tune_layers: int  = FINE_TUNE_LAYERS,
    save_path:        Path | None = None,
) -> dict:
    save_path = save_path or (CKPT_DIR / "cnn_best.pt")

    # ── Dataset splits ────────────────────────────────────────
    full_ds = CropImageDataset(img_dir=img_dir, mode="train")
    n       = len(full_ds)
    n_test  = int(n * 0.15)
    n_val   = int(n * 0.10)
    n_train = n - n_test - n_val

    train_ds, val_ds, test_ds = random_split(
        full_ds, [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(42)
    )

    # Override transform for val/test
    val_ds.dataset  = CropImageDataset(img_dir=img_dir, mode="eval")
    test_ds.dataset = CropImageDataset(img_dir=img_dir, mode="eval")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=0)

    model     = build_efficientnet(fine_tune_layers=fine_tune_layers).to(DEVICE)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=1e-4
    )
    scheduler  = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, epochs=epochs, steps_per_epoch=len(train_loader)
    )
    scaler_amp = GradScaler(enabled=DEVICE.type == "cuda")

    best_val_acc = 0.0
    no_improve   = 0
    history: dict[str, list] = {"train_loss": [], "val_acc": []}

    for epoch in range(1, epochs + 1):
        # ── Train ──────────────────────────────────────────
        model.train()
        t_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            with autocast(enabled=DEVICE.type == "cuda"):
                logits = model(imgs)
                loss   = criterion(logits, labels)
            scaler_amp.scale(loss).backward()
            scaler_amp.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler_amp.step(optimizer)
            scaler_amp.update()
            scheduler.step()
            t_loss += loss.item() * len(labels)
        t_loss /= len(train_loader.dataset)

        # ── Validate ───────────────────────────────────────
        val_acc, _, _ = evaluate_cnn(model, val_loader)
        history["train_loss"].append(t_loss)
        history["val_acc"].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), save_path)
            no_improve = 0
        else:
            no_improve += 1

        if epoch % 5 == 0 or epoch == 1:
            logger.info(
                f"Epoch {epoch:03d}/{epochs} | "
                f"train_loss={t_loss:.4f} | val_acc={val_acc:.4f}"
            )
        if no_improve >= patience:
            logger.info(f"Early stopping at epoch {epoch}.")
            break

    # ── Test evaluation ───────────────────────────────────────
    model.load_state_dict(torch.load(save_path, map_location=DEVICE))
    test_acc, all_preds, all_true = evaluate_cnn(model, test_loader)
    report = classification_report(all_true, all_preds, target_names=CLASSES, output_dict=True)

    metrics = {
        "test_accuracy":  round(test_acc, 4),
        "classification_report": report,
        "model_path":     str(save_path),
    }
    logger.success(f"CNN Test Accuracy: {test_acc:.4f}")
    logger.success(f"\n{classification_report(all_true, all_preds, target_names=CLASSES)}")
    return {"metrics": metrics, "history": history, "model": model}


@torch.no_grad()
def evaluate_cnn(
    model:  nn.Module,
    loader: DataLoader,
) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    all_preds, all_true = [], []
    for imgs, labels in loader:
        imgs = imgs.to(DEVICE)
        logits = model(imgs)
        preds  = logits.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds.tolist())
        all_true.extend(labels.numpy().tolist())
    acc = accuracy_score(all_true, all_preds)
    return acc, np.array(all_preds), np.array(all_true)


# ── Inference ─────────────────────────────────────────────────

def predict_image(
    image_path:  Path | str,
    model:       nn.Module | None = None,
    model_path:  Path | None = None,
) -> dict:
    """
    Classify a single crop image.
    Returns: {predicted_class, confidence, probabilities}
    """
    if model is None:
        p     = model_path or (CKPT_DIR / "cnn_best.pt")
        model = build_efficientnet(pretrained=False).to(DEVICE)
        model.load_state_dict(torch.load(p, map_location=DEVICE))
    model.eval()

    transform = CropImageDataset.EVAL_TRANSFORMS
    img = Image.open(image_path).convert("RGB")
    x   = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(x)
        probs  = torch.softmax(logits, dim=1)[0].cpu().numpy()

    idx        = int(probs.argmax())
    return {
        "predicted_class": CLASSES[idx],
        "confidence":      round(float(probs[idx]), 4),
        "probabilities": {
            "healthy":  round(float(probs[0]), 4),
            "stressed": round(float(probs[1]), 4),
            "pest":     round(float(probs[2]), 4),
        },
    }


# ── Entry point ───────────────────────────────────────────────

if __name__ == "__main__":
    result = train_cnn()
    logger.success(f"CNN training complete: {result['metrics']}")
