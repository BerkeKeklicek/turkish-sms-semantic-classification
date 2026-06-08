# Türkçe Spam ve Mesaj Kategori Sınıflandırma

Bu proje, Türkçe mesajları iki aşamada sınıflandırır:

1. Mesaj `spam` mı `ham` mı?
2. Mesaj hangi ana kategoriye ait? Hedef kategoriler: `bahis`, `kişisel`, `banka`, `eticaret`, `kamu`, `otp`

Model BERT gibi ağır bir yapı kullanmaz. 3. sınıf bilgisayar mühendisliği projesi için daha temiz ve savunulabilir olan `TF-IDF + LinearSVC` yaklaşımı kullanılır.

## Proje Yapısı

```text
data/spam.csv                    Veri seti
src/train.py                     Eğitim ve test scripti
src/predict.py                   Tek mesaj tahmini
src/api.py                       FastAPI backend servisi
src/preprocessing.py             Metin temizleme adımı
src/modeling.py                  Model pipeline tanımı
frontend/                        React + Node.js arayüzü
models/                          Eğitilmiş model dosyaları
reports/                         Metrikler, raporlar ve confusion matrix çıktıları
```

## Kurulum

VS Code terminalinde proje klasöründeyken:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

Bu klasörde sanal ortam hazırsa doğrudan şu komutlar kullanılabilir:

```powershell
.\.venv\Scripts\python.exe src\train.py
```

## Eğitim

```powershell
python src\train.py
```

Eğitim sonunda şu dosyalar oluşur:

```text
models/spam_label_model.joblib
models/category_model.joblib
reports/metrics.json
reports/spam_label_classification_report.txt
reports/category_6_classification_report.txt
reports/spam_label_confusion_matrix.png
reports/category_6_confusion_matrix.png
```

Son çalıştırmada alınan test metrikleri:

| Model | Accuracy | Weighted Precision | Weighted Recall | Weighted F1 |
| --- | ---: | ---: | ---: | ---: |
| Spam/Ham | 0.9392 | 0.9392 | 0.9392 | 0.9392 |
| 6 Kategori | 0.9804 | 0.9807 | 0.9804 | 0.9804 |

## Tahmin

```powershell
python src\predict.py "Canlı bahis bonusu kazandınız hemen giriş yapın"
```

JSON çıktı almak için:

```powershell
python src\predict.py "Kartınızda şüpheli işlem tespit edildi" --json
```

## Web Arayüzü

Uygulama iki ayrı terminalle çalışır.

1. FastAPI backend:

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api:app --reload
```

2. React frontend:

```powershell
cd frontend
npm install
npm run dev
```

Tarayıcıdan aç:

```text
http://localhost:5173
```

VS Code içinde `Terminal > Run Task...` menüsünden şu görevler de başlatılabilir:

```text
Backend: FastAPI
Frontend: React
```

FastAPI dokümantasyonu:

```text
http://127.0.0.1:8000/docs
```

Kullanılan API endpointleri:

```text
GET  /api/health
GET  /api/metrics
POST /api/predict
```

## Notlar

Spam/ham modeli veri setindeki tüm temiz satırlarla eğitilir. Kategori modeli ise proje kapsamındaki 6 hedef kategoriyle eğitilir; veri setindeki diğer kategori satırları kategori modeli eğitiminden çıkarılır.

Tekrar üretilebilir sonuç için train/test ayrımı `random_state=42` ile yapılır. Aynı veri seti ve aynı bağımlılıklarla metrikler aynı kalır.
