import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split

from config import (
    CATEGORY_MODEL_PATH,
    DEFAULT_DATA_PATH,
    METRICS_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    SPAM_MODEL_PATH,
    TARGET_CATEGORIES,
    TEST_SIZE,
)
from modeling import build_text_classifier


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Veri seti bulunamadi: {path}")

    df = pd.read_csv(path, encoding="utf-8-sig")
    required_columns = {"metin", "label", "kategori"}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"CSV icinde eksik kolon var: {missing}")

    df = df[["metin", "label", "kategori"]].copy()
    df["metin"] = df["metin"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["kategori"] = df["kategori"].astype(str).str.strip().str.lower()

    df = df[(df["metin"] != "") & (df["label"] != "") & (df["kategori"] != "")]
    df = df.drop_duplicates(subset=["metin", "label", "kategori"]).reset_index(drop=True)
    return df


def calculate_metrics(y_true, y_pred) -> dict:
    weighted = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    macro = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "weighted_precision": weighted[0],
        "weighted_recall": weighted[1],
        "weighted_f1": weighted[2],
        "macro_precision": macro[0],
        "macro_recall": macro[1],
        "macro_f1": macro[2],
        "classification_report": classification_report(
            y_true, y_pred, output_dict=True, zero_division=0
        ),
    }


def save_confusion_matrix(y_true, y_pred, labels: list[str], title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        labels=labels,
        cmap="Blues",
        colorbar=False,
        xticks_rotation=35,
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gercek")
    plt.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def train_and_evaluate(
    task_name: str,
    df: pd.DataFrame,
    target_column: str,
    model_path: Path,
    labels: list[str],
    test_size: float,
    random_state: int,
) -> dict:
    X_train, X_test, y_train, y_test = train_test_split(
        df["metin"],
        df[target_column],
        test_size=test_size,
        random_state=random_state,
        stratify=df[target_column],
    )

    model = build_text_classifier()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    metrics = calculate_metrics(y_test, y_pred)

    joblib.dump(model, model_path)

    report_text = classification_report(y_test, y_pred, digits=4, zero_division=0)
    (REPORTS_DIR / f"{task_name}_classification_report.txt").write_text(
        report_text, encoding="utf-8"
    )

    pd.DataFrame(
        {
            "metin": X_test.to_numpy(),
            "gercek": y_test.to_numpy(),
            "tahmin": y_pred,
        }
    ).to_csv(REPORTS_DIR / f"{task_name}_test_predictions.csv", index=False, encoding="utf-8-sig")

    save_confusion_matrix(
        y_test,
        y_pred,
        labels=labels,
        title=f"{task_name} Confusion Matrix",
        path=REPORTS_DIR / f"{task_name}_confusion_matrix.png",
    )

    return {
        "task": task_name,
        "target_column": target_column,
        "rows": len(df),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "classes": labels,
        "model_path": str(model_path),
        "metrics": metrics,
    }


def print_result(result: dict) -> None:
    metrics = result["metrics"]
    print(f"\n{result['task']}")
    print(f"  satir: {result['rows']} | train: {result['train_rows']} | test: {result['test_rows']}")
    print(f"  accuracy          : {metrics['accuracy']:.4f}")
    print(f"  weighted precision: {metrics['weighted_precision']:.4f}")
    print(f"  weighted recall   : {metrics['weighted_recall']:.4f}")
    print(f"  weighted f1       : {metrics['weighted_f1']:.4f}")
    print(f"  macro f1          : {metrics['macro_f1']:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Turkce spam ve kategori modellerini egitir.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="CSV veri seti yolu")
    parser.add_argument("--test-size", type=float, default=TEST_SIZE, help="Test orani")
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE, help="Tekrarlanabilir bolme degeri")
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset(args.data)
    missing_categories = sorted(set(TARGET_CATEGORIES).difference(df["kategori"].unique()))
    if missing_categories:
        raise ValueError(f"Veri setinde hedef kategori eksik: {missing_categories}")

    category_df = df[df["kategori"].isin(TARGET_CATEGORIES)].copy()

    spam_result = train_and_evaluate(
        task_name="spam_label",
        df=df,
        target_column="label",
        model_path=SPAM_MODEL_PATH,
        labels=["ham", "spam"],
        test_size=args.test_size,
        random_state=args.random_state,
    )

    category_result = train_and_evaluate(
        task_name="category_6",
        df=category_df,
        target_column="kategori",
        model_path=CATEGORY_MODEL_PATH,
        labels=TARGET_CATEGORIES,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    summary = {
        "data_path": str(args.data),
        "random_state": args.random_state,
        "test_size": args.test_size,
        "duplicate_removed_rows": int(len(pd.read_csv(args.data, encoding="utf-8-sig")) - len(df)),
        "all_clean_rows": len(df),
        "category_model_rows": len(category_df),
        "target_categories": TARGET_CATEGORIES,
        "results": {
            "spam_label": spam_result,
            "category_6": category_result,
        },
    }
    METRICS_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Egitim tamamlandi.")
    print_result(spam_result)
    print_result(category_result)
    print(f"\nMetrikler: {METRICS_PATH}")
    print(f"Modeller : {MODELS_DIR}")


if __name__ == "__main__":
    main()
