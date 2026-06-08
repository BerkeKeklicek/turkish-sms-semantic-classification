# Proje Raporu

## Amaç

Bu projenin amacı Türkçe mesajları önce `spam` / `ham` olarak ayırmak, ardından mesajı 6 ana kategoriden birine sınıflandırmaktır:

`bahis`, `kişisel`, `banka`, `eticaret`, `kamu`, `otp`

## Veri Seti

Veri seti `metin`, `label`, `kategori` kolonlarından oluşur.

Eğitim scripti çalışırken:

- Boş metin ve boş etiketler temizlenir.
- Tam tekrar eden satırlar çıkarılır.
- Spam/ham modeli tüm temiz veri üzerinden eğitilir.
- Kategori modeli yalnızca 6 hedef kategoriye ait satırlar üzerinden eğitilir.

## Kullanılan Yöntem

Model hattı:

1. Metin normalizasyonu
2. Kelime tabanlı TF-IDF özellikleri
3. Karakter tabanlı TF-IDF özellikleri
4. LinearSVC sınıflandırıcı


## Değerlendirme

Train/test ayrımı:

- Test oranı: %20
- Stratified split: Evet
- Random state: 42

Detaylı metrikler eğitimden sonra `reports/metrics.json` ve `reports/*_classification_report.txt` dosyalarında bulunur.

Son çalıştırmada elde edilen özet sonuçlar:

| Model | Veri Satırı | Test Satırı | Accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Spam/Ham | 14302 | 2861 | 0.9392 | 0.9392 | 0.9392 | 0.9392 |
| 6 Kategori | 5863 | 1173 | 0.9804 | 0.9807 | 0.9804 | 0.9804 |

Spam/ham modelinde spam sınıfının tekil sonuçları:

| Sınıf | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| spam | 0.8930 | 0.8930 | 0.8930 |

## Çalıştırma

```powershell
python src\train.py
python src\predict.py "Canlı bahis bonusu kazandınız hemen giriş yapın"
```

Web arayüzü için:

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api:app --reload
cd frontend
npm run dev
```

Arayüz `http://localhost:5173` adresinden açılır. Backend API `http://127.0.0.1:8000` üzerinde çalışır.

## Proje Kapsamı

Bu proje akademik bir sınıflandırma projesidir. Gerçek üretim sistemlerinde veri kayması, yeni spam türleri, kullanıcı gizliliği, model güncelleme sıklığı ve yanlış pozitif maliyeti ayrıca ele alınmalıdır.
