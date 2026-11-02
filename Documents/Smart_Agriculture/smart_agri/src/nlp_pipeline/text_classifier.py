"""
src/nlp_pipeline/text_classifier.py
────────────────────────────────────────────────────────────────
Phase 3 – Text Classification

Classes:
  Urgent_Pest          – Immediate pest threat
  Nutrient_Deficiency  – Nutrient or fertilizer issue
  Normal_Update        – Routine farm update

Two models:
  1. TF-IDF + Logistic Regression (baseline)
  2. BERT fine-tuned (bert-base-uncased)

Run:
    python -m src.nlp_pipeline.text_classifier
"""

from __future__ import annotations

import json
import pickle
import re
from pathlib import Path

import numpy as np
import torch
from loguru import logger
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer,
)
from datasets import Dataset
import evaluate

ROOT     = Path(__file__).resolve().parents[2]
CKPT_DIR = ROOT / "models" / "checkpoints"
CLF_DIR  = CKPT_DIR / "bert_clf"
CLF_DIR.mkdir(parents=True, exist_ok=True)

BASE_MODEL = "bert-base-uncased"
CLASSES    = ["Urgent_Pest", "Nutrient_Deficiency", "Normal_Update"]
LABEL2ID   = {c: i for i, c in enumerate(CLASSES)}
ID2LABEL   = {i: c for c, i in LABEL2ID.items()}


# ── Dataset builder ───────────────────────────────────────────

PEST_KWORDS     = ["urgent", "pest", "armyworm", "aphid", "insect",
                   "spray", "outbreak", "infestation", "borer", "thrips"]
NUTRIENT_KWORDS = ["nutrient", "deficiency", "nitrogen", "phosphorus",
                   "potassium", "fertilizer", "urea", "npk", "zinc"]
NORMAL_KWORDS   = ["normal", "healthy", "monitoring", "scheduled",
                   "on track", "field capacity", "regular", "update"]


def _auto_label(text: str) -> str:
    t = text.lower()
    pest_score    = sum(k in t for k in PEST_KWORDS)
    nutri_score   = sum(k in t for k in NUTRIENT_KWORDS)
    normal_score  = sum(k in t for k in NORMAL_KWORDS)
    if pest_score >= 2 and pest_score > nutri_score:
        return "Urgent_Pest"
    if nutri_score >= 2:
        return "Nutrient_Deficiency"
    return "Normal_Update"


def build_clf_dataset() -> tuple[list[str], list[str]]:
    notes_path = ROOT / "data" / "synthetic" / "agriculture_notes.txt"
    if not notes_path.exists():
        from src.data_ingestion.sensor_simulator import generate_agriculture_notes
        generate_agriculture_notes()

    texts, labels = [], []
    for line in notes_path.read_text().splitlines():
        text = re.sub(r"^\[.*?\]\s*", "", line.strip())
        if len(text) < 20:
            continue
        texts.append(text)
        labels.append(_auto_label(text))
    return texts, labels


# ── TF-IDF + LR ───────────────────────────────────────────────

def train_tfidf(
    texts:  list[str],
    labels: list[str],
    save_path: Path | None = None,
) -> tuple[Pipeline, dict]:
    save_path = save_path or (CKPT_DIR / "tfidf_clf.pkl")

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2), max_features=15000, sublinear_tf=True
        )),
        ("clf",   LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    pipe.fit(X_train, y_train)
    preds  = pipe.predict(X_test)
    f1     = f1_score(y_test, preds, average="weighted")
    report = classification_report(y_test, preds, target_names=CLASSES, output_dict=True)
    logger.success(f"TF-IDF + LR  F1={f1:.4f}")
    logger.info(f"\n{classification_report(y_test, preds, target_names=CLASSES)}")

    with open(save_path, "wb") as f:
        pickle.dump(pipe, f)
    logger.success(f"TF-IDF model saved → {save_path}")
    return pipe, report


# ── BERT fine-tuning ──────────────────────────────────────────

def train_bert_clf(
    texts:      list[str],
    labels:     list[str],
    epochs:     int = 5,
    batch_size: int = 16,
    max_len:    int = 128,
    save_dir:   Path = CLF_DIR,
) -> dict:
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    def tokenize(batch):
        return tokenizer(batch["text"], padding="max_length",
                         truncation=True, max_length=max_len)

    train_ds = Dataset.from_dict({
        "text":  X_train,
        "label": [LABEL2ID[l] for l in y_train],
    }).map(tokenize, batched=True)

    eval_ds = Dataset.from_dict({
        "text":  X_test,
        "label": [LABEL2ID[l] for l in y_test],
    }).map(tokenize, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels = len(CLASSES),
        id2label   = ID2LABEL,
        label2id   = LABEL2ID,
    )
    metric = evaluate.load("f1")

    def compute_metrics(p):
        preds  = np.argmax(p.predictions, axis=1)
        labels_arr = p.label_ids
        f1 = metric.compute(predictions=preds, references=labels_arr, average="weighted")
        return f1

    args = TrainingArguments(
        output_dir                  = str(save_dir),
        num_train_epochs            = epochs,
        per_device_train_batch_size = batch_size,
        per_device_eval_batch_size  = batch_size,
        evaluation_strategy         = "epoch",
        save_strategy               = "epoch",
        load_best_model_at_end      = True,
        metric_for_best_model       = "f1",
        logging_steps               = 20,
        report_to                   = "none",
    )
    trainer = Trainer(
        model           = model,
        args            = args,
        train_dataset   = train_ds,
        eval_dataset    = eval_ds,
        tokenizer       = tokenizer,
        compute_metrics = compute_metrics,
    )
    logger.info(f"Fine-tuning BERT classifier for {epochs} epochs …")
    trainer.train()
    trainer.save_model(str(save_dir))
    tokenizer.save_pretrained(str(save_dir))
    logger.success(f"BERT classifier saved → {save_dir}")

    # Evaluate
    preds_raw = trainer.predict(eval_ds)
    preds     = np.argmax(preds_raw.predictions, axis=1)
    report    = classification_report(
        [LABEL2ID[l] for l in y_test], preds,
        target_names=CLASSES, output_dict=True
    )
    logger.info(f"\n{classification_report([LABEL2ID[l] for l in y_test], preds, target_names=CLASSES)}")
    return report


# ── Inference ─────────────────────────────────────────────────

_tfidf_pipeline = None
_bert_pipeline  = None


def predict_tfidf(text: str) -> tuple[str, float]:
    global _tfidf_pipeline
    if _tfidf_pipeline is None:
        p = CKPT_DIR / "tfidf_clf.pkl"
        if not p.exists():
            raise FileNotFoundError(f"TF-IDF model not found: {p}")
        with open(p, "rb") as f:
            _tfidf_pipeline = pickle.load(f)
    pred   = _tfidf_pipeline.predict([text])[0]
    proba  = _tfidf_pipeline.predict_proba([text])[0]
    return pred, float(proba.max())


def predict_bert_clf(text: str, model_dir: Path = CLF_DIR) -> tuple[str, float]:
    global _bert_pipeline
    if _bert_pipeline is None:
        if not model_dir.exists():
            raise FileNotFoundError(f"BERT clf model not found: {model_dir}")
        from transformers import pipeline as hf_pipeline
        _bert_pipeline = hf_pipeline(
            "text-classification",
            model     = str(model_dir),
            tokenizer = str(model_dir),
            device    = 0 if torch.cuda.is_available() else -1,
        )
    result = _bert_pipeline(text, truncation=True, max_length=128)[0]
    return result["label"], float(result["score"])


# ── Entry point ───────────────────────────────────────────────

def main() -> None:
    logger.info("Building classification dataset …")
    texts, labels = build_clf_dataset()
    logger.info(f"  Samples: {len(texts)} | Classes: {set(labels)}")

    # TF-IDF baseline
    logger.info("Training TF-IDF + Logistic Regression baseline …")
    pipe, tfidf_report = train_tfidf(texts, labels)

    # BERT
    logger.info("Fine-tuning BERT classifier …")
    bert_report = train_bert_clf(texts, labels)

    # Compare
    logger.success("\n── Model Comparison ──")
    for model_name, report in [("TF-IDF+LR", tfidf_report), ("BERT", bert_report)]:
        f1 = report.get("weighted avg", {}).get("f1-score", 0)
        logger.success(f"  {model_name:<12} F1={f1:.4f}")


if __name__ == "__main__":
    main()
