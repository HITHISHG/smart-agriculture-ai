"""
src/api/routers/nlp_router.py
────────────────────────────────────────────────────────────────
POST /api/v1/nlp/analyze
  – Run NER (PEST, DISEASE, NUTRIENT, CROP entities)
  – Run text classification (Urgent_Pest | Nutrient_Deficiency | Normal_Update)
  – Store result in nlp_results table
"""

from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from loguru import logger
from sqlalchemy.orm import Session

from src.db import NLPResult, get_session

router = APIRouter()


# ── Schemas ───────────────────────────────────────────────────

class NLPAnalyzeRequest(BaseModel):
    text:       str  = Field(..., min_length=5, max_length=2000)
    run_ner:    bool = Field(True,  description="Run named entity recognition")
    run_clf:    bool = Field(True,  description="Run text classification")
    model_name: str  = Field("bert", description="bert | tfidf-lr")

    model_config = {"json_schema_extra": {"example": {
        "text": "Urgent pest alert: Fall Armyworm detected in Rice plots. "
                "Nutrient deficiency observed – soil phosphorus very low.",
        "run_ner": True, "run_clf": True, "model_name": "bert"
    }}}


class EntityItem(BaseModel):
    text:  str
    label: str
    start: int
    end:   int


class NLPAnalyzeResponse(BaseModel):
    text:           str
    classification: Optional[str] = None
    clf_confidence: Optional[float] = None
    entities:       List[EntityItem]
    model_ner:      str
    model_clf:      str
    stored_id:      Optional[int] = None
    timestamp:      str


# ── Route ─────────────────────────────────────────────────────

@router.post("/analyze", response_model=NLPAnalyzeResponse)
async def analyze_text(
    req:     NLPAnalyzeRequest,
    session: Session = Depends(get_session),
) -> NLPAnalyzeResponse:
    """
    Analyze agricultural text:
    1. Extract named entities (PEST, DISEASE, NUTRIENT, CROP)
    2. Classify the text priority (Urgent_Pest | Nutrient_Deficiency | Normal_Update)
    """
    entities: List[dict]  = []
    classification: Optional[str]  = None
    clf_conf: Optional[float] = None
    model_ner = "rule-based"
    model_clf = "rule-based"

    # ── NER ───────────────────────────────────────────────────
    if req.run_ner:
        try:
            from src.nlp_pipeline.bert_ner import predict_ner
            entities  = predict_ner(req.text)
            model_ner = "distilbert-ner"
        except FileNotFoundError:
            entities  = _rule_based_ner(req.text)
            model_ner = "rule-based-ner"
        except Exception as exc:
            logger.warning(f"NER error: {exc}. Falling back to rule-based.")
            entities  = _rule_based_ner(req.text)
            model_ner = "rule-based-ner"

    # ── Classification ────────────────────────────────────────
    if req.run_clf:
        try:
            if req.model_name == "tfidf-lr":
                from src.nlp_pipeline.text_classifier import predict_tfidf
                classification, clf_conf = predict_tfidf(req.text)
                model_clf = "tfidf-lr"
            else:
                from src.nlp_pipeline.text_classifier import predict_bert_clf
                classification, clf_conf = predict_bert_clf(req.text)
                model_clf = "bert-classifier"
        except FileNotFoundError:
            classification, clf_conf = _rule_based_clf(req.text)
            model_clf = "rule-based-clf"
        except Exception as exc:
            logger.warning(f"Classification error: {exc}. Falling back.")
            classification, clf_conf = _rule_based_clf(req.text)
            model_clf = "rule-based-clf"

    # ── Persist ───────────────────────────────────────────────
    record = NLPResult(
        source_text    = req.text,
        classification = classification,
        confidence     = clf_conf,
        model_name     = f"{model_ner}+{model_clf}",
    )
    record.set_entities(entities)
    stored_id = None
    try:
        session.add(record)
        session.commit()
        session.refresh(record)
        stored_id = record.id
    except Exception as db_exc:
        logger.warning(f"DB write failed: {db_exc}")
        session.rollback()

    return NLPAnalyzeResponse(
        text           = req.text,
        classification = classification,
        clf_confidence = clf_conf,
        entities       = [EntityItem(**e) for e in entities],
        model_ner      = model_ner,
        model_clf      = model_clf,
        stored_id      = stored_id,
        timestamp      = datetime.utcnow().isoformat(),
    )


# ── Rule-based fallbacks ──────────────────────────────────────

PEST_KEYWORDS     = {"armyworm", "aphid", "hopper", "borer", "thrips", "mite",
                     "whitefly", "mealybug", "pest", "insect"}
DISEASE_KEYWORDS  = {"blight", "blast", "rust", "wilt", "mildew", "rot",
                     "fungus", "pathogen", "disease"}
NUTRIENT_KEYWORDS = {"nitrogen", "phosphorus", "potassium", "zinc", "iron",
                     "deficiency", "fertilizer", "npk"}
CROP_KEYWORDS     = {"rice", "wheat", "maize", "cotton", "soybean",
                     "tomato", "potato", "barley", "millet", "sugarcane"}


def _rule_based_ner(text: str) -> List[dict]:
    entities = []
    text_l = text.lower()
    for word in text.split():
        clean = word.strip(".,;:!?").lower()
        if clean in PEST_KEYWORDS:
            start = text_l.find(clean)
            entities.append({"text": word, "label": "PEST",     "start": start, "end": start + len(clean)})
        elif clean in DISEASE_KEYWORDS:
            start = text_l.find(clean)
            entities.append({"text": word, "label": "DISEASE",  "start": start, "end": start + len(clean)})
        elif clean in NUTRIENT_KEYWORDS:
            start = text_l.find(clean)
            entities.append({"text": word, "label": "NUTRIENT", "start": start, "end": start + len(clean)})
        elif clean in CROP_KEYWORDS:
            start = text_l.find(clean)
            entities.append({"text": word, "label": "CROP",     "start": start, "end": start + len(clean)})
    return entities


def _rule_based_clf(text: str) -> tuple:
    text_l = text.lower()
    if "urgent" in text_l and any(k in text_l for k in PEST_KEYWORDS):
        return "Urgent_Pest", 0.85
    if any(k in text_l for k in NUTRIENT_KEYWORDS):
        return "Nutrient_Deficiency", 0.75
    return "Normal_Update", 0.70
