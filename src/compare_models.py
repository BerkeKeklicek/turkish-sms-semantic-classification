from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from config import DEFAULT_DATA_PATH, PROJECT_ROOT, RANDOM_STATE, TARGET_CATEGORIES, TEST_SIZE
from preprocessing import TurkishTextNormalizer
from train import load_dataset


REPORT_PATH = PROJECT_ROOT / "reports" / "alternative_models_comparison_report.md"
BERT_MODEL_NAME = "dbmdz/bert-base-turkish-cased"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def build_feature_union() -> FeatureUnion:
    return FeatureUnion(
        transformer_list=[
            (
                "word_tfidf",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.95,
                    sublinear_tf=True,
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=2,
                    max_df=0.95,
                    sublinear_tf=True,
                ),
            ),
        ]
    )


def build_classical_models(seed: int) -> dict[str, Pipeline]:
    return {
        "LinearSVC": Pipeline(
            steps=[
                ("normalize", TurkishTextNormalizer()),
                ("features", build_feature_union()),
                ("classifier", LinearSVC(class_weight="balanced", random_state=seed)),
            ]
        ),
        "Logistic Regression": Pipeline(
            steps=[
                ("normalize", TurkishTextNormalizer()),
                ("features", build_feature_union()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=3000,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "Naive Bayes": Pipeline(
            steps=[
                ("normalize", TurkishTextNormalizer()),
                ("features", build_feature_union()),
                ("classifier", MultinomialNB(alpha=0.5)),
            ]
        ),
    }


def calculate_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, Any]:
    weighted = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    macro = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "weighted_precision": float(weighted[0]),
        "weighted_recall": float(weighted[1]),
        "weighted_f1": float(weighted[2]),
        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),
        "classification_report": classification_report(
            y_true, y_pred, output_dict=True, zero_division=0
        ),
    }


@dataclass
class TaskSplit:
    name: str
    labels: list[str]
    X_train: pd.Series
    X_test: pd.Series
    y_train: pd.Series
    y_test: pd.Series
    total_rows: int


def create_task_splits(df: pd.DataFrame, test_size: float, random_state: int) -> dict[str, TaskSplit]:
    spam_df = df.copy()
    category_df = df[df["kategori"].isin(TARGET_CATEGORIES)].copy()

    spam_split = train_test_split(
        spam_df["metin"],
        spam_df["label"],
        test_size=test_size,
        random_state=random_state,
        stratify=spam_df["label"],
    )
    category_split = train_test_split(
        category_df["metin"],
        category_df["kategori"],
        test_size=test_size,
        random_state=random_state,
        stratify=category_df["kategori"],
    )

    return {
        "spam_label": TaskSplit(
            name="spam_label",
            labels=["ham", "spam"],
            X_train=spam_split[0],
            X_test=spam_split[1],
            y_train=spam_split[2],
            y_test=spam_split[3],
            total_rows=len(spam_df),
        ),
        "category_6": TaskSplit(
            name="category_6",
            labels=TARGET_CATEGORIES,
            X_train=category_split[0],
            X_test=category_split[1],
            y_train=category_split[2],
            y_test=category_split[3],
            total_rows=len(category_df),
        ),
    }


def train_classical_model(model: Pipeline, split: TaskSplit) -> dict[str, Any]:
    fitted_model = clone(model)
    started = time.perf_counter()
    fitted_model.fit(split.X_train, split.y_train)
    training_time_seconds = time.perf_counter() - started
    predictions = fitted_model.predict(split.X_test)
    metrics = calculate_metrics(split.y_test, predictions)
    return {
        "training_time_seconds": training_time_seconds,
        "metrics": metrics,
    }


def train_bert_model(
    split: TaskSplit,
    seed: int,
    model_name: str,
    epochs: int,
    max_length: int,
    batch_size: int,
    learning_rate: float,
) -> dict[str, Any]:
    try:
        import torch
        from torch.utils.data import DataLoader, Dataset
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "BERT icin torch ve transformers kurulu degil."
        ) from exc

    if not torch.cuda.is_available():
        raise RuntimeError("GPU bulunamadi. BERT egitimi icin CUDA gerekli.")

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)

    label_to_id = {label: idx for idx, label in enumerate(split.labels)}
    id_to_label = {idx: label for label, idx in label_to_id.items()}

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    class EncodedTextDataset(Dataset):
        def __init__(self, texts: list[str], labels: list[str]) -> None:
            self.encodings = tokenizer(
                texts,
                padding="max_length",
                truncation=True,
                max_length=max_length,
            )
            self.labels = [label_to_id[label] for label in labels]

        def __len__(self) -> int:
            return len(self.labels)

        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            item = {
                key: torch.tensor(value[idx], dtype=torch.long)
                for key, value in self.encodings.items()
            }
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
            return item

    train_dataset = EncodedTextDataset(split.X_train.astype(str).tolist(), split.y_train.tolist())
    test_dataset = EncodedTextDataset(split.X_test.astype(str).tolist(), split.y_test.tolist())

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(split.labels),
        id2label=id_to_label,
        label2id=label_to_id,
    )
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    started = time.perf_counter()
    for epoch_index in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_loss = 0.0
        for batch in train_loader:
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                outputs = model(**batch)
                loss = outputs.loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            epoch_loss += float(loss.detach().item())

        avg_loss = epoch_loss / max(1, len(train_loader))
        print(
            f"BERT {split.name} epoch {epoch_index + 1}/{epochs} tamamlandi | ortalama loss={avg_loss:.4f}"
        )
    training_time_seconds = time.perf_counter() - started

    model.eval()
    predicted_ids: list[int] = []
    with torch.no_grad():
        for batch in test_loader:
            labels = batch.pop("labels")
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(**batch).logits
            predicted_ids.extend(torch.argmax(logits, dim=-1).detach().cpu().tolist())
            _ = labels

    predictions = np.array([id_to_label[idx] for idx in predicted_ids], dtype=object)
    metrics = calculate_metrics(split.y_test, predictions)

    del model
    del train_loader
    del test_loader
    torch.cuda.empty_cache()

    return {
        "training_time_seconds": training_time_seconds,
        "metrics": metrics,
        "bert_config": {
            "model_name": model_name,
            "epochs": epochs,
            "max_length": max_length,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "device": str(device),
            "gpu_name": gpu_name,
            "gpu_memory_gb": round(gpu_memory_gb, 2),
        },
    }


def format_float(value: float | None, digits: int = 4) -> str:
    if value is None:
        return "-"
    return f"{value:.{digits}f}"


def format_seconds(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    minutes = seconds / 60
    return f"{seconds:.2f} sn ({minutes:.2f} dk)"


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    header_line = "| " + " | ".join(headers) + " |"
    separator_line = "| " + " | ".join(["---"] * len(headers)) + " |"
    row_lines = ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join([header_line, separator_line, *row_lines])


def build_report(
    results: dict[str, dict[str, Any]],
    metadata: dict[str, Any],
) -> str:
    spam_rows: list[list[str]] = []
    spam_class_rows: list[list[str]] = []
    category_rows: list[list[str]] = []

    for model_name, model_results in results.items():
        spam_metrics = model_results["spam_label"]["metrics"]
        category_metrics = model_results["category_6"]["metrics"]

        spam_rows.append(
            [
                model_name,
                format_float(spam_metrics["accuracy"]),
                format_float(spam_metrics["weighted_precision"]),
                format_float(spam_metrics["weighted_recall"]),
                format_float(spam_metrics["weighted_f1"]),
                format_float(spam_metrics["macro_f1"]),
                format_seconds(model_results["spam_label"]["training_time_seconds"]),
            ]
        )

        spam_class = spam_metrics["classification_report"]["spam"]
        spam_class_rows.append(
            [
                model_name,
                format_float(float(spam_class["precision"])),
                format_float(float(spam_class["recall"])),
                format_float(float(spam_class["f1-score"])),
            ]
        )

        category_rows.append(
            [
                model_name,
                format_float(category_metrics["accuracy"]),
                format_float(category_metrics["weighted_precision"]),
                format_float(category_metrics["weighted_recall"]),
                format_float(category_metrics["weighted_f1"]),
                format_float(category_metrics["macro_f1"]),
                format_seconds(model_results["category_6"]["training_time_seconds"]),
            ]
        )

    classical_setup = ", ".join(metadata["classical_models"])
    bert_setup = metadata.get("bert_config")

    lines = [
        "# Alternatif Model Karşılaştırma Raporu",
        "",
        "Bu dosya sadece karşılaştırma amaçlıdır. Projenin çalışan ana modeli hâlâ LinearSVC'dir.",
        "",
        "## Deney Kurulumu",
        "",
        f"- Oluşturulma zamanı: {metadata['generated_at']}",
        f"- Veri yolu: `{metadata['data_path']}`",
        f"- Temiz toplam satır: {metadata['all_clean_rows']}",
        f"- 6 kategori satırı: {metadata['category_rows']}",
        f"- Test oranı: {metadata['test_size']}",
        f"- Random state: {metadata['random_state']}",
        f"- Klasik modeller: {classical_setup}",
    ]

    if bert_setup:
        lines.extend(
            [
                f"- BERT modeli: `{bert_setup['model_name']}`",
                f"- BERT cihazı: `{bert_setup['device']}`",
                f"- GPU: `{bert_setup['gpu_name']}` ({bert_setup['gpu_memory_gb']} GB)",
                f"- BERT epoch sayısı: {bert_setup['epochs']}",
                f"- BERT batch size: {bert_setup['batch_size']}",
                f"- BERT max length: {bert_setup['max_length']}",
                f"- BERT learning rate: {bert_setup['learning_rate']}",
            ]
        )

    lines.extend(
        [
            "",
            "## Spam/Ham Genel Sonuçlar",
            "",
            markdown_table(
                [
                    "Model",
                    "Accuracy",
                    "Weighted Precision",
                    "Weighted Recall",
                    "Weighted F1",
                    "Macro F1",
                    "Eğitim Süresi",
                ],
                spam_rows,
            ),
            "",
            "## Spam Sınıfı Özel Sonuçları",
            "",
            markdown_table(
                ["Model", "Spam Precision", "Spam Recall", "Spam F1"],
                spam_class_rows,
            ),
            "",
            "## 6 Kategori Genel Sonuçlar",
            "",
            markdown_table(
                [
                    "Model",
                    "Accuracy",
                    "Weighted Precision",
                    "Weighted Recall",
                    "Weighted F1",
                    "Macro F1",
                    "Eğitim Süresi",
                ],
                category_rows,
            ),
            "",
            "## Nasıl Üretildi",
            "",
            "Bu sonuçlar aynı veri temizleme mantığı ve aynı `train_test_split(test_size=0.2, random_state=42, stratify=...)` yaklaşımıyla üretildi.",
            "",
            "Klasik modeller için metin akışı:",
            "",
            "1. `TurkishTextNormalizer` ile metin temizleme",
            "2. Kelime TF-IDF + karakter TF-IDF özellikleri",
            "3. Sınıflandırıcı eğitimi",
            "4. Test seti üzerinde `classification_report`, `accuracy_score`, `precision_recall_fscore_support` ile ölçüm",
            "",
            "BERT için metin akışı:",
            "",
            "1. Hugging Face tokenizer ile tokenization",
            "2. GPU üzerinde BERT fine-tuning",
            "3. Test seti üzerinde aynı metriklerle ölçüm",
            "",
            f"Komut: `{' '.join(metadata['command'])}`",
            "",
            f"Not: Bu karşılaştırma dosyası ile ana proje raporları ayrıdır. Ana proje raporları `spam_label_classification_report.txt` ve `category_6_classification_report.txt` dosyalarında kalmaya devam eder.",
        ]
    )

    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LinearSVC, Logistic Regression, Naive Bayes ve BERT karsilastirmasi"
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--test-size", type=float, default=TEST_SIZE)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    parser.add_argument("--bert-model", default=BERT_MODEL_NAME)
    parser.add_argument("--bert-epochs", type=int, default=2)
    parser.add_argument("--bert-max-length", type=int, default=96)
    parser.add_argument("--bert-batch-size", type=int, default=4)
    parser.add_argument("--bert-learning-rate", type=float, default=2e-5)
    parser.add_argument("--skip-bert", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.random_state)

    report_dir = REPORT_PATH.parent
    report_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(args.data)
    splits = create_task_splits(df, args.test_size, args.random_state)

    results: dict[str, dict[str, Any]] = {}
    classical_models = build_classical_models(args.random_state)

    for model_name, model in classical_models.items():
        print(f"\n{model_name} egitimi basliyor...")
        results[model_name] = {}
        for task_name, split in splits.items():
            outcome = train_classical_model(model, split)
            results[model_name][task_name] = outcome
            print(
                f"  {task_name}: acc={outcome['metrics']['accuracy']:.4f} | "
                f"weighted_f1={outcome['metrics']['weighted_f1']:.4f} | "
                f"sure={outcome['training_time_seconds']:.2f} sn"
            )

    bert_config: dict[str, Any] | None = None
    if not args.skip_bert:
        print("\nBERT egitimi basliyor...")
        results["BERT"] = {}
        for task_name, split in splits.items():
            outcome = train_bert_model(
                split=split,
                seed=args.random_state,
                model_name=args.bert_model,
                epochs=args.bert_epochs,
                max_length=args.bert_max_length,
                batch_size=args.bert_batch_size,
                learning_rate=args.bert_learning_rate,
            )
            bert_config = outcome["bert_config"]
            results["BERT"][task_name] = outcome
            print(
                f"  {task_name}: acc={outcome['metrics']['accuracy']:.4f} | "
                f"weighted_f1={outcome['metrics']['weighted_f1']:.4f} | "
                f"sure={outcome['training_time_seconds']:.2f} sn"
            )

    metadata = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "data_path": str(args.data),
        "all_clean_rows": len(df),
        "category_rows": len(df[df["kategori"].isin(TARGET_CATEGORIES)]),
        "test_size": args.test_size,
        "random_state": args.random_state,
        "classical_models": list(classical_models.keys()),
        "bert_config": bert_config,
        "command": [sys.executable, *sys.argv],
    }

    report_text = build_report(results, metadata)
    REPORT_PATH.write_text(report_text, encoding="utf-8")
    print(f"\nKarsilastirma raporu yazildi: {REPORT_PATH}")


if __name__ == "__main__":
    main()
