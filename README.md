# Kardiyovasküler Hastalık ve Diyabet Risk Tahmini

Zeki Sistemlere Giriş dersi için geliştirdiğimiz bir makine öğrenmesi ve karar destek projesi. İki açık veri setini ilişkisel bir SQLite veritabanına aktardık, dört farklı algoritmayı aynı koşullarda eğitip karşılaştırdık, en iyi modelin kararlarını SHAP ile açıkladık ve hepsini bir Streamlit arayüzünde topladık.

> ⚠️ Bu bir ders projesidir. Gerçek tıbbi teşhis veya tedavi kararı için kullanılamaz.

## Özellikler

- **Yeni hasta risk analizi:** Klinik değerleri girerek kalp-damar hastalığı veya diyabet riski tahmini alınır. Tahminin hangi özniteliklerden etkilendiği SHAP ile gösterilir, girilen hasta ve tahmin veritabanına kaydedilir.
- **Model karşılaştırma:** Logistic Regression, Random Forest, XGBoost ve SVM modellerinin test metrikleri ve global SHAP önem sıralamaları.
- **Veritabanı ve SQL raporlama:** Tablolardaki kayıtların incelenmesi ve hazır SQL sorgularıyla raporlama.

## Ekran görüntüleri

**Yeni hasta risk analizi:** Tahmin edilen risk ve bu hastanın sonucunu en çok etkileyen faktörler

![Yeni hasta risk analizi](Docs/screenshots/1_risk_analizi.png)

**Model karşılaştırma:** Dört algoritmanın test metrikleri, ROC eğrileri ve confusion matrix

![Model karşılaştırma](Docs/screenshots/2_model_karsilastirma.png)

**Veritabanı ve SQL raporlama**

![Veritabanı ve SQL raporlama](Docs/screenshots/3_veritabani_sql.png)

## Sonuçlar

Veri her iki görevde de %70 eğitim, %15 doğrulama ve %15 test olarak bölündü. Modeller doğrulama kümesindeki ROC-AUC değerine göre seçildi, test kümesi seçime katılmadı. Aşağıda en iyi modelin (her iki görevde de XGBoost) test sonuçları var:

| Görev | ROC-AUC | F1 | Recall | Precision |
|---|---:|---:|---:|---:|
| Kardiyovasküler hastalık | 0.803 | 0.740 | 0.834 | 0.665 |
| Diyabet | 0.980 | 0.818 | 0.723 | 0.941 |
| Diyabet (HbA1c ve kan şekeri olmadan) | 0.841 | 0.393 | 0.598 | 0.293 |

Diyabet veri setindeki etiket, HbA1c ve kan şekerinden oluşan tanı kriterlerinden büyük ölçüde türetilmiş durumda. Bu yüzden 0.98'lik sonuç, erken risk öngörüsünden çok tanı kuralının yeniden öğrenilmesini yansıtıyor. Bu etkiyi ölçmek için modelleri bu iki öznitelik olmadan da eğittik (son satır).

### Modeli ne etkiliyor? (SHAP)

| Kardiyovasküler hastalık | Diyabet |
|---|---|
| ![Kardiyovasküler SHAP](Docs/figures/cardiovascular_shap_beeswarm.png) | ![Diyabet SHAP](Docs/figures/diabetes_shap_beeswarm.png) |

Diğer modellerin sonuçları, hiperparametreler, karar eşiği seçimi, kalibrasyon ve veri setlerinin sınırlılıkları [`Docs/experiment_results.md`](Docs/experiment_results.md) dosyasında.

## Kullanılan teknolojiler

Python · scikit-learn · XGBoost · SHAP · Streamlit · Plotly · pandas · SQLite

## Kurulum ve çalıştırma

Python 3.10–3.13 gerekiyor (3.14 ile bazı kütüphaneler kurulamıyor). Proje klasöründe:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Mac veya Linux'ta `.\.venv\Scripts\python.exe` yerine `.venv/bin/python` yazın.

Uygulama tarayıcıda `http://localhost:8501` adresinde açılır. Veritabanı ve eğitilmiş modeller repoda bulunduğu için ek bir adıma gerek yok. Modeller `requirements.txt` dosyasındaki sürümlerle eğitildi, farklı sürümlerle yüklenemeyebilir.

### Her şeyi sıfırdan üretmek

Veritabanını ve modelleri yeniden oluşturmak için (yaklaşık 2 dakika sürer):

```powershell
.\.venv\Scripts\python.exe -m src.etl_loader
.\.venv\Scripts\python.exe -m src.train_evaluate
.\.venv\Scripts\python.exe -m src.explainability
```

## Proje yapısı

```
├── app.py                 Streamlit arayüzü
├── src/
│   ├── config.py          Yollar, sabitler ve öznitelik tanımları
│   ├── db_manager.py      SQLite şeması ve veritabanı işlemleri
│   ├── etl_loader.py      Ham veriyi temizleyip veritabanına aktarır
│   ├── preprocessing.py   Ön işleme pipeline'ları
│   ├── train_evaluate.py  Model eğitimi, eşik seçimi ve değerlendirme
│   └── explainability.py  SHAP açıklamaları
├── Datasets/              Ham CSV dosyaları
├── data/saglik_risk.db    SQLite veritabanı
├── models/                Eğitilmiş modeller ve değerlendirme çıktıları
└── Docs/                  ER diyagramı, SQL sorguları, deney sonuçları, SHAP grafikleri
```

## Veri setleri

- [Cardiovascular Disease Dataset](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset) (Kaggle), `cardio_train.csv`
- [Diabetes Prediction Dataset](https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset) (Kaggle), `diabetes_prediction_dataset.csv`

## Geliştirenler

- Kurtuluş Hayta ([@haytakurtulus](https://github.com/haytakurtulus))
- Emirhan Ustaalioğlu ([@EmirhanUstaalioglu](https://github.com/EmirhanUstaalioglu))
