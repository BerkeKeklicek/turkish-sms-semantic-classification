import argparse
import json
from pathlib import Path

import joblib

from config import CATEGORY_MODEL_PATH, SPAM_MODEL_PATH


def load_model(path: Path):
    if not path.exists():
        raise SystemExit(f"Model bulunamadi: {path}\nOnce egitim icin: python src/train.py")
    return joblib.load(path)


def probability_map(model, text: str) -> dict[str, float]:
    if not hasattr(model, "predict_proba"):
        return {}

    probabilities = model.predict_proba([text])[0]
    classes = model.classes_
    return {
        str(class_name): round(float(probability), 4)
        for class_name, probability in zip(classes, probabilities)
    }


def predict_message(text: str) -> dict:
    spam_model = load_model(SPAM_MODEL_PATH)
    category_model = load_model(CATEGORY_MODEL_PATH)

    label = str(spam_model.predict([text])[0])
    category = str(category_model.predict([text])[0])

    return {
        "metin": text,
        "label": label,
        "label_probabilities": probability_map(spam_model, text),
        "kategori": category,
        "category_probabilities": probability_map(category_model, text),
    }


def format_probabilities(probabilities: dict[str, float], limit: int | None = None) -> str:
    items = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)
    if limit is not None:
        items = items[:limit]
    return ", ".join(f"{label}: {score:.2%}" for label, score in items)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tek bir mesaj icin spam/ham ve kategori tahmini yapar.")
    parser.add_argument("text", nargs="*", help="Tahmin edilecek mesaj metni")
    parser.add_argument("--json", action="store_true", help="Sonucu JSON olarak yazdir")
    args = parser.parse_args()

    message = " ".join(args.text).strip()
    if not message:
        message = input("Mesaj girin: ").strip()
    if not message:
        raise SystemExit("Bos mesaj tahmin edilemez.")

    result = predict_message(message)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    print(f"Spam/Ham tahmini : {result['label']}")
    if result["label_probabilities"]:
        print(f"Spam/Ham olasilik: {format_probabilities(result['label_probabilities'])}")
    print(f"Kategori tahmini : {result['kategori']}")
    if result["category_probabilities"]:
        print(f"Kategori ilk 3   : {format_probabilities(result['category_probabilities'], limit=3)}")


if __name__ == "__main__":
    main()
