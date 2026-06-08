# Turkish SMS Semantic Classification

Turkce kisa mesajlari iki ayrik gorevde siniflandiran bir metin isleme projesi:

1. Mesaj `spam` mi `ham` mi?
2. Mesaj hangi ana kategoriye ait? `bahis`, `kişisel`, `banka`, `eticaret`, `kamu`, `otp`

Uretimde kullanan ana model `TF-IDF + LinearSVC` tabanlidir. `Logistic Regression`, `Naive Bayes` ve `BERT` ise sadece karsilastirma deneyleri icin kullanilmistir.

## Ozet

- Iki gorevli siniflandirma sistemi: spam/ham ve 6 kategori
- FastAPI tabanli backend
- React + Vite tabanli web arayuzu
- Komut satiri ile tek mesaj tahmini
- Model egitimi, test metrikleri ve confusion matrix ciktilari
- Alternatif algoritmalarla karsilastirma raporu

> Not: Node.js ayrica bir backend olarak kullanilmiyor. Yalnizca React/Vite frontend ortamini calistirmak ve build etmek icin kullaniliyor.

## Proje Yapisi

| Yol | Aciklama |
| --- | --- |
| `data/spam.csv` | Ham veri seti |
| `src/train.py` | Egitim, test, metrik uretimi ve model kaydi |
| `src/predict.py` | Komut satirindan tek mesaj tahmini |
| `src/api.py` | FastAPI servis katmani |
| `src/preprocessing.py` | Metin normalizasyonu |
| `src/modeling.py` | Ana TF-IDF + LinearSVC pipeline tanimi |
| `src/compare_models.py` | LinearSVC, Logistic Regression, Naive Bayes ve BERT karsilastirmasi |
| `frontend/` | React + Vite kullanan web arayuzu |
| `models/` | Egitilmis model dosyalari |
| `reports/` | Metrikler, classification report, confusion matrix ve karsilastirma raporu |

## Veri Seti

Veri seti `metin`, `label`, `kategori` sutunlarindan olusur.

- Ham satir sayisi: `14552`
- Temizleme sonrasi satir sayisi: `14302`
- Cikartilan tekrar eden satir sayisi: `250`

Spam/ham dagilimi:

| Sinif | Satir Sayisi |
| --- | ---: |
| `ham` | `10237` |
| `spam` | `4065` |

Kategori modeli icin secilen 6 hedef sinif:

| Kategori | Satir Sayisi |
| --- | ---: |
| `bahis` | `975` |
| `kişisel` | `922` |
| `banka` | `1146` |
| `eticaret` | `1005` |
| `kamu` | `922` |
| `otp` | `893` |

Veri setinde bunlarin disinda `eğitim`, `dolandırıcılık`, `kargo`, `yatırım`, `hukuk`, `istihdam`, `abonelik`, `emlak`, `ulaşım`, `güvenlik`, `seyahat`, `siyasi`, `sağlık`, `stk` gibi ek kategoriler de bulunur. Kategori modeli proje kapsaminda yalnizca 6 hedef sinif ile egitilir.

## Ana Model

Ana model `src/modeling.py` icinde tanimlanir ve su akisi izler:

1. `TurkishTextNormalizer` ile metin temizleme
2. Kelime tabanli TF-IDF ozellikleri
3. Karakter tabanli TF-IDF ozellikleri
4. `LinearSVC` siniflandirici

Kullanilan ayarlar:

- Kelime TF-IDF: `ngram_range=(1, 2)`, `min_df=2`, `max_df=0.95`, `sublinear_tf=True`
- Karakter TF-IDF: `ngram_range=(3, 5)`, `min_df=2`, `max_df=0.95`, `sublinear_tf=True`
- Siniflandirici: `LinearSVC(class_weight="balanced", random_state=42)`

Bu yapi, Turkce kisa mesajlarda hem kelime duzeyindeki anlamsal ipuclari hem de karakter duzeyindeki yazim varyasyonlarini ayni anda kullanir.

## Egitim ve Test

Egitim scripti: [`src/train.py`](src/train.py)

Scriptin yaptiklari:

- CSV veri setini okur
- Bos ve tekrar eden kayitlari temizler
- Spam/ham modeli icin tum temiz veriyi kullanir
- Kategori modeli icin sadece 6 hedef kategoriyi kullanir
- Veriyi `%80 egitim / %20 test` olarak stratified sekilde ayirir
- Modeli egitir
- `accuracy`, `precision`, `recall`, `F1` hesaplar
- Classification report uretir
- Confusion matrix gorselleri kaydeder
- Test tahminlerini CSV olarak yazar
- Model dosyalarini `joblib` ile kaydeder
- Genel metrik ozeti icin `reports/metrics.json` dosyasini uretir

Tekrar uretilebilirlik icin:

- `test_size = 0.20`
- `random_state = 42`
- `stratify = hedef sutun`

## Ana Sonuclar

### Spam/Ham

| Metrik | Deger |
| --- | ---: |
| Accuracy | `0.9392` |
| Weighted Precision | `0.9392` |
| Weighted Recall | `0.9392` |
| Weighted F1 | `0.9392` |
| Macro F1 | `0.9253` |

Spam sinifi icin:

| Sinif | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| `spam` | `0.8930` | `0.8930` | `0.8930` |

### 6 Kategori

| Metrik | Deger |
| --- | ---: |
| Accuracy | `0.9804` |
| Weighted Precision | `0.9807` |
| Weighted Recall | `0.9804` |
| Weighted F1 | `0.9804` |
| Macro F1 | `0.9807` |

`reports/metrics.json`, `reports/spam_label_classification_report.txt` ve `reports/category_6_classification_report.txt` dosyalari test ciktilarinin ayrintili halini icerir.

## Karsilastirma Deneyleri

Ana sistem degistirilmeden, ayni temiz veri ve ayni split mantigi ile su algoritmalar ayrica test edilmistir:

- `LinearSVC`
- `Logistic Regression`
- `Naive Bayes`
- `BERT`

Detayli rapor: [`reports/alternative_models_comparison_report.md`](reports/alternative_models_comparison_report.md)

### Spam/Ham Karsilastirmasi

| Model | Accuracy | Weighted F1 | Spam F1 | Egitim Suresi |
| --- | ---: | ---: | ---: | ---: |
| `LinearSVC` | `0.9392` | `0.9392` | `0.8930` | `1.82 sn` |
| `Logistic Regression` | `0.9207` | `0.9214` | `0.8651` | `1.71 sn` |
| `Naive Bayes` | `0.8854` | `0.8859` | `0.8015` | `1.56 sn` |
| `BERT` | `0.9518` | `0.9514` | `0.9133` | `549.22 sn` |

### 6 Kategori Karsilastirmasi

| Model | Accuracy | Weighted F1 | Egitim Suresi |
| --- | ---: | ---: | ---: |
| `LinearSVC` | `0.9804` | `0.9804` | `0.79 sn` |
| `Logistic Regression` | `0.9778` | `0.9779` | `1.37 sn` |
| `Naive Bayes` | `0.9616` | `0.9616` | `0.63 sn` |
| `BERT` | `0.9770` | `0.9769` | `223.62 sn` |

### BERT Deneyi

- Model: `dbmdz/bert-base-turkish-cased`
- Cihaz: `CUDA`
- GPU: `NVIDIA GeForce RTX 3050 Laptop GPU`
- Epoch: `2`
- Batch size: `4`
- Max length: `96`
- Learning rate: `2e-05`

`BERT`, spam/ham gorevinde en yuksek accuracy degerini vermistir; ancak egitim suresi ve donanim gereksinimi daha yuksektir. Kategori gorevinde ise en iyi sonuc yine `LinearSVC` ile alinmistir.

## Backend

FastAPI servis dosyasi: [`src/api.py`](src/api.py)

Endpointler:

- `GET /api/health`
- `GET /api/metrics`
- `POST /api/predict`

Backend su isi yapar:

- Egitilmis modelleri `joblib` ile yukler
- Kullanici mesajini alir
- Spam/ham ve kategori tahmini yapar
- Sonucu JSON olarak frontend’e dondurur
- Metrikleri frontend’den gorulecek sekilde servis eder

`LinearSVC` dogrudan olasilik uretmedigi icin, arayuzde gosterilen skorlar karar mesafesinden normalize edilen goreli guven skorlaridir.

## Web Arayuzu

Frontend klasoru: [`frontend/`](frontend/)

Arayuz dosyalari:

- [`frontend/src/App.jsx`](frontend/src/App.jsx)
- [`frontend/src/main.jsx`](frontend/src/main.jsx)
- [`frontend/src/styles.css`](frontend/src/styles.css)
- [`frontend/vite.config.js`](frontend/vite.config.js)

Arayuz ozellikleri:

- Mesaj giris alani
- Ornek mesaj butonlari
- Spam/ham sonucu
- Kategori sonucu
- Skor cublari
- Backend saglik kontrolu
- Model metriklerini ekranda gosteren kartlar

`vite.config.js` icindeki proxy ayari sayesinde `/api` istekleri gelistirme ortaminda FastAPI’ye yonlendirilir.

## Tahmin Araci

Komut satiri tahmin dosyasi: [`src/predict.py`](src/predict.py)

Ornek kullanim:

```powershell
.\.venv\Scripts\python.exe src\predict.py "Canli bahis bonusu kazandiniz hemen giris yapin"
```

JSON cikti:

```powershell
.\.venv\Scripts\python.exe src\predict.py "Kartinizda supheli islem tespit edildi" --json
```

## Kurulum

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

Istege bagli olarak karsilastirma deneyleri icin ek bagimliliklar:

```powershell
pip install -r requirements-comparison.txt
```

## Calistirma

### Egitim

```powershell
.\.venv\Scripts\python.exe src\train.py
```

### Backend

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api:app --reload
```

### Frontend

```powershell
cd frontend
npm install
npm run dev
```

Tarayici adresi:

```text
http://localhost:5173
```

FastAPI dokumantasyonu:

```text
http://127.0.0.1:8000/docs
```

### Karsilastirma Deneyi

```powershell
.\.venv\Scripts\python.exe src\compare_models.py
```

## VS Code

Bu projede VS Code icin hazir görevler ve Python ayarlari bulunur:

- `.vscode/tasks.json`
- `.vscode/settings.json`

Bu sayede proje klasorunu acinca dogru `.venv` kullanilir ve backend/frontend kolayca calistirilir.

## Lisans

Bu proje `MIT License` altinda yayimlanmistir. Ayrintilar icin [`LICENSE`](LICENSE) dosyasina bakabilirsin.
