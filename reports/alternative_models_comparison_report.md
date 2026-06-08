# Alternatif Model Karşılaştırma Raporu

Bu dosya sadece karşılaştırma amaçlıdır. Projenin çalışan ana modeli hâlâ LinearSVC'dir.

## Deney Kurulumu

- Oluşturulma zamanı: 2026-05-05 15:44:54
- Veri yolu: `C:\Users\Hp\OneDrive\Masaüstü\turkce-spam-kategori\data\spam.csv`
- Temiz toplam satır: 14302
- 6 kategori satırı: 5863
- Test oranı: 0.2
- Random state: 42
- Klasik modeller: LinearSVC, Logistic Regression, Naive Bayes
- BERT modeli: `dbmdz/bert-base-turkish-cased`
- BERT cihazı: `cuda`
- GPU: `NVIDIA GeForce RTX 3050 Laptop GPU` (4.0 GB)
- BERT epoch sayısı: 2
- BERT batch size: 4
- BERT max length: 96
- BERT learning rate: 2e-05

## Spam/Ham Genel Sonuçlar

| Model | Accuracy | Weighted Precision | Weighted Recall | Weighted F1 | Macro F1 | Eğitim Süresi |
| --- | --- | --- | --- | --- | --- | --- |
| LinearSVC | 0.9392 | 0.9392 | 0.9392 | 0.9392 | 0.9253 | 1.82 sn (0.03 dk) |
| Logistic Regression | 0.9207 | 0.9231 | 0.9207 | 0.9214 | 0.9045 | 1.71 sn (0.03 dk) |
| Naive Bayes | 0.8854 | 0.8866 | 0.8854 | 0.8859 | 0.8604 | 1.56 sn (0.03 dk) |
| BERT | 0.9518 | 0.9515 | 0.9518 | 0.9514 | 0.9400 | 549.22 sn (9.15 dk) |

## Spam Sınıfı Özel Sonuçları

| Model | Spam Precision | Spam Recall | Spam F1 |
| --- | --- | --- | --- |
| LinearSVC | 0.8930 | 0.8930 | 0.8930 |
| Logistic Regression | 0.8368 | 0.8954 | 0.8651 |
| Naive Bayes | 0.7890 | 0.8143 | 0.8015 |
| BERT | 0.9332 | 0.8942 | 0.9133 |

## 6 Kategori Genel Sonuçlar

| Model | Accuracy | Weighted Precision | Weighted Recall | Weighted F1 | Macro F1 | Eğitim Süresi |
| --- | --- | --- | --- | --- | --- | --- |
| LinearSVC | 0.9804 | 0.9807 | 0.9804 | 0.9804 | 0.9807 | 0.79 sn (0.01 dk) |
| Logistic Regression | 0.9778 | 0.9781 | 0.9778 | 0.9779 | 0.9781 | 1.37 sn (0.02 dk) |
| Naive Bayes | 0.9616 | 0.9620 | 0.9616 | 0.9616 | 0.9618 | 0.63 sn (0.01 dk) |
| BERT | 0.9770 | 0.9772 | 0.9770 | 0.9769 | 0.9772 | 223.62 sn (3.73 dk) |

## Nasıl Üretildi

Bu sonuçlar aynı veri temizleme mantığı ve aynı `train_test_split(test_size=0.2, random_state=42, stratify=...)` yaklaşımıyla üretildi.

Klasik modeller için metin akışı:

1. `TurkishTextNormalizer` ile metin temizleme
2. Kelime TF-IDF + karakter TF-IDF özellikleri
3. Sınıflandırıcı eğitimi
4. Test seti üzerinde `classification_report`, `accuracy_score`, `precision_recall_fscore_support` ile ölçüm

BERT için metin akışı:

1. Hugging Face tokenizer ile tokenization
2. GPU üzerinde BERT fine-tuning
3. Test seti üzerinde aynı metriklerle ölçüm

Komut: `C:\Users\Hp\OneDrive\Masaüstü\turkce-spam-kategori\.venv\Scripts\python.exe src\compare_models.py`

Not: Bu karşılaştırma dosyası ile ana proje raporları ayrıdır. Ana proje raporları `spam_label_classification_report.txt` ve `category_6_classification_report.txt` dosyalarında kalmaya devam eder.
