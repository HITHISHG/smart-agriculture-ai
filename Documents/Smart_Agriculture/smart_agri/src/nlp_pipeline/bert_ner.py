"""
src/nlp_pipeline/bert_ner.py
────────────────────────────────────────────────────────────────
Phase 3 – Named Entity Recognition using DistilBERT

Entities recognised:
  PEST      – pest names (armyworm, aphid …)
  DISEASE   – plant diseases (blight, blast …)
  NUTRIENT  – nutrient mentions (nitrogen, phosphorus …)
  CROP      – crop names (Rice, Wheat …)

Approach:
  1. Build a synthetic NER dataset from agriculture_notes.txt
  2. Fine-tune distilbert-base-uncased with token classification
  3. Save to models/checkpoints/ner_model/
  4. Provide predict_ner() for inference

Run:
    python -m src.nlp_pipeline.bert_ner
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

import torch
import numpy as np
from loguru import logger
from transformers import (
    AutoTokenizer, AutoModelForTokenClassification,
    TrainingArguments, Trainer, DataCollatorForTokenClassification,
)
from datasets import Dataset
import evaluate

ROOT     = Path(__file__).resolve().parents[2]
CKPT_DIR = ROOT / "models" / "checkpoints" / "ner_model"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

BASE_MODEL = "distilbert-base-uncased"
LABELS     = ["O", "B-PEST", "I-PEST", "B-DISEASE", "I-DISEASE",
              "B-NUTRIENT", "I-NUTRIENT", "B-CROP", "I-CROP"]
LABEL2ID   = {l: i for i, l in enumerate(LABELS)}
ID2LABEL   = {i: l for l, i in LABEL2ID.items()}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Dataset builder ───────────────────────────────────────────

PEST_WORDS     = {"armyworm", "aphid", "hopper", "borer", "thrips",
                  "whitefly", "mealybug", "mite", "weevil"}
DISEASE_WORDS  = {"blight", "blast", "rust", "wilt", "mildew",
                  "rot", "scorch", "mosaic"}
NUTRIENT_WORDS = {"nitrogen", "phosphorus", "potassium", "zinc",
                  "iron", "calcium", "magnesium", "npk", "urea"}
CROP_WORDS     = {"rice", "wheat", "maize", "cotton", "soybean",
                  "tomato", "potato", "barley", "millet", "sugarcane"}


def _label_tokens(tokens: list[str]) -> list[str]:
    """Assign BIO tags to a token list via dictionary lookup."""
    tags   = []
    prev   = "O"
    for tok in tokens:
        clean = tok.lower().strip(".,;:!?'\"()")
        if clean in PEST_WORDS:
            tag = "B-PEST" if prev != "I-PEST" and prev != "B-PEST" else "I-PEST"
        elif clean in DISEASE_WORDS:
            tag = "B-DISEASE" if prev != "I-DISEASE" and prev != "B-DISEASE" else "I-DISEASE"
        elif clean in NUTRIENT_WORDS:
            tag = "B-NUTRIENT" if prev != "I-NUTRIENT" and prev != "B-NUTRIENT" else "I-NUTRIENT"
        elif clean in CROP_WORDS:
            tag = "B-CROP" if prev != "I-CROP" and prev != "B-CROP" else "I-CROP"
        else:
            tag = "O"
        tags.append(tag)
        prev = tag
    return tags


def build_ner_dataset(n_samples: int = 300) -> list[dict]:
    """Build token-classification examples from agriculture_notes.txt."""
    notes_path = ROOT / "data" / "synthetic" / "agriculture_notes.txt"
    if not notes_path.exists():
        from src.data_ingestion.sensor_simulator import generate_agriculture_notes
        generate_agriculture_notes()

    lines = [l.strip() for l in notes_path.read_text().splitlines() if l.strip()]
    samples = []
    for line in lines[:n_samples]:
        # Strip metadata prefix
        text = re.sub(r"^\[.*?\]\s*", "", line)
        tokens = text.split()
        tags   = _label_tokens(tokens)
        samples.append({"tokens": tokens, "ner_tags": [LABEL2ID[t] for t in tags]})
    return samples


# ── Tokenisation helper ───────────────────────────────────────

def _tokenize_and_align(examples: dict, tokenizer) -> dict:
    tokenized = tokenizer(
        examples["tokens"],
        is_split_into_words=True,
        padding="max_length",
        truncation=True,
        max_length=128,
    )
    all_labels = []
    for i, labels in enumerate(examples["ner_tags"]):
        word_ids  = tokenized.word_ids(batch_index=i)
        prev_word = None
        label_ids = []
        for wid in word_ids:
            if wid is None:
                label_ids.append(-100)
            elif wid != prev_word:
                label_ids.append(labels[wid])
            else:
                label_ids.append(-100)  # subword tokens ignored
            prev_word = wid
        all_labels.append(label_ids)
    tokenized["labels"] = all_labels
    return tokenized


# ── Training ──────────────────────────────────────────────────

def train_ner(
    n_samples: int = 300,
    epochs:    int = 5,
    batch_size:int = 16,
    save_dir:  Path = CKPT_DIR,
) -> None:
    logger.info("Building NER training data …")
    samples = build_ner_dataset(n_samples)

    split   = int(len(samples) * 0.85)
    train_d = Dataset.from_list(samples[:split])
    eval_d  = Dataset.from_list(samples[split:])

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model     = AutoModelForTokenClassification.from_pretrained(
        BASE_MODEL, num_labels=len(LABELS),
        id2label=ID2LABEL, label2id=LABEL2ID,
    )

    train_tok = train_d.map(lambda ex: _tokenize_and_align(ex, tokenizer),
                             batched=True, remove_columns=train_d.column_names)
    eval_tok  = eval_d.map(lambda ex: _tokenize_and_align(ex, tokenizer),
                            batched=True, remove_columns=eval_d.column_names)

    seqeval  = evaluate.load("seqeval")

    def compute_metrics(p):
        predictions, labels = p
        predictions = np.argmax(predictions, axis=2)
        true_preds  = [
            [ID2LABEL[pred] for pred, lbl in zip(prediction, label) if lbl != -100]
            for prediction, label in zip(predictions, labels)
        ]
        true_labels = [
            [ID2LABEL[lbl] for lbl in label if lbl != -100]
            for label in labels
        ]
        result = seqeval.compute(predictions=true_preds, references=true_labels)
        return {"f1": result["overall_f1"], "precision": result["overall_precision"],
                "recall": result["overall_recall"]}

    collator = DataCollatorForTokenClassification(tokenizer)
    args     = TrainingArguments(
        output_dir              = str(save_dir),
        num_train_epochs        = epochs,
        per_device_train_batch_size = batch_size,
        per_device_eval_batch_size  = batch_size,
        evaluation_strategy     = "epoch",
        save_strategy           = "epoch",
        load_best_model_at_end  = True,
        metric_for_best_model   = "f1",
        logging_steps           = 20,
        report_to               = "none",
    )
    trainer = Trainer(
        model           = model,
        args            = args,
        train_dataset   = train_tok,
        eval_dataset    = eval_tok,
        tokenizer       = tokenizer,
        data_collator   = collator,
        compute_metrics = compute_metrics,
    )
    logger.info(f"Training DistilBERT NER for {epochs} epochs …")
    trainer.train()
    trainer.save_model(str(save_dir))
    tokenizer.save_pretrained(str(save_dir))
    logger.success(f"NER model saved → {save_dir}")


# ── Inference ─────────────────────────────────────────────────

_ner_pipeline = None


def predict_ner(text: str, model_dir: Path = CKPT_DIR) -> list[dict]:
    """
    Extract named entities from agricultural text.
    Returns list of {text, label, start, end}.
    """
    global _ner_pipeline
    if _ner_pipeline is None:
        if not model_dir.exists():
            raise FileNotFoundError(
                f"NER model not found: {model_dir}\n"
                "Run: python -m src.nlp_pipeline.bert_ner"
            )
        from transformers import pipeline
        _ner_pipeline = pipeline(
            "ner",
            model     = str(model_dir),
            tokenizer = str(model_dir),
            aggregation_strategy = "simple",
            device    = 0 if torch.cuda.is_available() else -1,
        )

    raw = _ner_pipeline(text)
    entities = []
    for ent in raw:
        entities.append({
            "text":  ent["word"],
            "label": ent["entity_group"],
            "start": ent["start"],
            "end":   ent["end"],
        })
    return entities


# ── Entry point ───────────────────────────────────────────────

if __name__ == "__main__":
    train_ner()
    sample = ("Urgent: Fall Armyworm detected in Rice crop. "
              "High nitrogen application recommended to counter blight.")
    entities = predict_ner(sample)
    logger.info(f"Entities: {json.dumps(entities, indent=2)}")
