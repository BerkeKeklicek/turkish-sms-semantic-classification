import re
import unicodedata

from sklearn.base import BaseEstimator, TransformerMixin


def normalize_text(text: object) -> str:
    """SMS/metin verisini TF-IDF icin sade ve tutarli hale getirir."""
    value = unicodedata.normalize("NFKC", str(text))
    value = value.lower().replace("i̇", "i")
    value = re.sub(r"https?://\S+|www\.\S+", " url ", value)
    value = re.sub(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", " email ", value)
    value = re.sub(r"\d+([.,]\d+)?", " sayi ", value)
    value = re.sub(r"[^\w\sçğıöşü]", " ", value, flags=re.UNICODE)
    value = re.sub(r"\s+", " ", value).strip()
    return value


class TurkishTextNormalizer(BaseEstimator, TransformerMixin):
    """scikit-learn Pipeline icinde kullanilan metin temizleme adimi."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [normalize_text(text) for text in X]
