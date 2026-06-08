from __future__ import annotations

import json
import math
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import CATEGORY_MODEL_PATH, METRICS_PATH, SPAM_MODEL_PATH, TARGET_CATEGORIES


LABEL_DISPLAY = {
    "ham": "Ham",
    "spam": "Spam",
}

CATEGORY_DISPLAY = {
    "bahis": "Bahis",
    "kişisel": "Kişisel",
    "banka": "Banka",
    "eticaret": "E-Ticaret",
    "kamu": "Kamu",
    "otp": "OTP",
}


class PredictRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=5000)


class ScoreItem(BaseModel):
    label: str
    display_label: str
    score: float


class PredictResponse(BaseModel):
    message: str
    label: str
    label_display: str
    category: str
    category_display: str
    is_spam: bool
    confidence: float
    label_scores: list[ScoreItem]
    category_scores: list[ScoreItem]


def display_label(value: str, mapping: dict[str, str]) -> str:
    return mapping.get(value, value.title())


def softmax(values: list[float]) -> list[float]:
    if not values:
        return []

    max_value = max(values)
    exps = [math.exp(value - max_value) for value in values]
    total = sum(exps)
    if total == 0:
        return [1 / len(values)] * len(values)
    return [value / total for value in exps]


def model_scores(model: Any, text: str, mapping: dict[str, str]) -> list[ScoreItem]:
    classes = [str(class_name) for class_name in model.classes_]

    if hasattr(model, "predict_proba"):
        raw_scores = model.predict_proba([text])[0].tolist()
    else:
        decision = model.decision_function([text])
        if getattr(decision, "ndim", 1) == 1:
            margin = float(decision[0])
            raw_scores = softmax([-margin, margin])
        else:
            raw_scores = softmax([float(value) for value in decision[0]])

    items = [
        ScoreItem(
            label=label,
            display_label=display_label(label, mapping),
            score=round(float(score), 4),
        )
        for label, score in zip(classes, raw_scores)
    ]
    return sorted(items, key=lambda item: item.score, reverse=True)


@lru_cache(maxsize=1)
def load_models():
    missing_paths = [
        str(path)
        for path in [SPAM_MODEL_PATH, CATEGORY_MODEL_PATH]
        if not path.exists()
    ]
    if missing_paths:
        joined = ", ".join(missing_paths)
        raise RuntimeError(f"Model dosyasi bulunamadi: {joined}")

    return {
        "spam": joblib.load(SPAM_MODEL_PATH),
        "category": joblib.load(CATEGORY_MODEL_PATH),
    }


def read_metrics() -> dict[str, Any]:
    if not METRICS_PATH.exists():
        return {}
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


app = FastAPI(
    title="Türkçe Spam Kategori API",
    description="Mesajları spam/ham ve kategori olarak sınıflandıran FastAPI servisi.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, Any]:
    try:
        load_models()
        model_status = "ready"
    except RuntimeError as exc:
        model_status = str(exc)

    return {
        "status": "ok",
        "models": model_status,
        "target_categories": TARGET_CATEGORIES,
    }


@app.get("/api/metrics")
def metrics() -> dict[str, Any]:
    return read_metrics()


@app.post("/api/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    message = request.message.strip()
    if not message:
        raise HTTPException(status_code=422, detail="Mesaj bos olamaz.")

    try:
        models = load_models()
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    spam_model = models["spam"]
    category_model = models["category"]

    label = str(spam_model.predict([message])[0])
    category = str(category_model.predict([message])[0])

    label_scores = model_scores(spam_model, message, LABEL_DISPLAY)
    category_scores = model_scores(category_model, message, CATEGORY_DISPLAY)
    confidence = next(
        (item.score for item in label_scores if item.label == label),
        label_scores[0].score if label_scores else 0,
    )

    return PredictResponse(
        message=message,
        label=label,
        label_display=display_label(label, LABEL_DISPLAY),
        category=category,
        category_display=display_label(category, CATEGORY_DISPLAY),
        is_spam=label == "spam",
        confidence=confidence,
        label_scores=label_scores,
        category_scores=category_scores,
    )
