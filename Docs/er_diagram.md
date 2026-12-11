# Veritabanı Varlık-İlişki (ER) Diyagramı ve Şema Tasarımı

Bu belge, Kardiyovasküler Hastalık ve Diyabet Risk Tahmin Sistemi için tasarlanan ilişkisel SQLite veritabanının (`data/saglik_risk.db`) varlık-ilişki yapısını, birincil/yabancı anahtar (`PK`/`FK`) bağlantılarını ve kısıtlarını tanımlar.

Veritabanında tüm bağlantılarda `PRAGMA foreign_keys = ON` aktiftir. Şema büyük ölçüde 3. Normal Form (3NF) prensiplerini izleyerek (bilinçli denormalizasyonlar: türetilmiş `bmi` / `pulse_pressure` kolonları ve sorgu kolaylığı için `predictions.patient_id`) ortak hasta demografisi (`patients`), hastalığa özgü klinik ölçümler (`cardio_records`, `diabetes_records`), model deney kayıtları (`model_runs`) ve açıklanabilir tahmin logları (`predictions`) şeklinde 5 ilişkisel tabloya ayrılmıştır.

## Varlık-İlişki (ER) Diyagramı

```mermaid
erDiagram
    patients ||--o{ cardio_records : "sahip_olur"
    patients ||--o{ diabetes_records : "sahip_olur"
    patients ||--o{ predictions : "icin_uretilir"
    cardio_records ||--o{ predictions : "degerlendirilir"
    diabetes_records ||--o{ predictions : "degerlendirilir"
    model_runs ||--o{ predictions : "tahmin_yapar"

    patients {
        INTEGER patient_id PK
        REAL age
        TEXT sex
        TEXT data_source
        TEXT created_at
    }

    cardio_records {
        INTEGER record_id PK
        INTEGER patient_id FK
        TEXT dataset_split
        REAL height_cm
        REAL weight_kg
        REAL bmi
        INTEGER ap_hi
        INTEGER ap_lo
        INTEGER pulse_pressure
        INTEGER cholesterol
        INTEGER glucose_cat
        INTEGER smoke
        INTEGER alco
        INTEGER active
        INTEGER target_label
        TEXT recorded_at
    }

    diabetes_records {
        INTEGER record_id PK
        INTEGER patient_id FK
        TEXT dataset_split
        INTEGER hypertension
        INTEGER heart_disease
        TEXT smoking_history
        REAL bmi
        REAL hba1c_level
        REAL blood_glucose_level
        INTEGER target_label
        TEXT recorded_at
    }

    model_runs {
        INTEGER run_id PK
        TEXT task_type
        TEXT model_name
        TEXT model_version
        TEXT feature_set
        TEXT best_params_json
        TEXT split_evaluated
        REAL decision_threshold
        REAL accuracy
        REAL precision_score
        REAL recall_score
        REAL f1_score
        REAL roc_auc
        REAL brier_score
        REAL training_seconds
        TEXT model_path
        INTEGER is_best
        INTEGER is_active
        TEXT trained_at
    }

    predictions {
        INTEGER prediction_id PK
        INTEGER patient_id FK
        INTEGER cardio_record_id FK
        INTEGER diabetes_record_id FK
        INTEGER run_id FK
        TEXT task_type
        INTEGER predicted_class
        REAL risk_probability
        TEXT risk_level
        TEXT shap_top_features_json
        TEXT predicted_at
    }
```

## Tablo Rolleri ve Tasarım Kararları

| Tablo | Görev | Temel Kısıtlar ve Özellikler |
|---|---|---|
| `patients` | Tüm hastaların ortak demografik profili | `age` (0–120), `sex` (`Female`/`Male`/`Other`), `data_source` (`benchmark_cardio`, `benchmark_diabetes`, `live_ui`, `local_tr` vb.) |
| `cardio_records` | Kardiyovasküler klinik ölçümler ve hedef etiket | `dataset_split` (`train`/`val`/`test`/`live`), fizyolojik `CHECK` sınırları, türetilmiş `bmi` ve `pulse_pressure` |
| `diabetes_records` | Diyabet klinik ölçümleri ve hedef etiket | `dataset_split` (`train`/`val`/`test`/`live`), `hba1c_level`, `blood_glucose_level`, `smoking_history` |
| `model_runs` | Eğitilen ML modellerinin sürümlü metrik ve hiperparametre arşivi | `task_type`, `model_version` (eğitim oturumu etiketi), `feature_set` (`full`/`no_glycemic` ablasyon), `split_evaluated` (`val`/`test`), Validation'da seçilen `decision_threshold`, `accuracy`, `precision_score`, `recall_score`, `f1_score`, `roc_auc`, `brier_score`, `best_params_json`, `is_best`, `is_active` (son eğitim oturumu = 1; eski ama tahminlerde kullanılmış koşular denetim izi için 0 olarak saklanır) |
| `predictions` | Canlı/geçmiş tekil hasta tahmin logları ve SHAP özetleri | `task_type` ile uyumlu `cardio_record_id` / `diabetes_record_id` karşılıklı dışlayıcı `CHECK` kısıtı, `shap_top_features_json`, `predicted_at` |
