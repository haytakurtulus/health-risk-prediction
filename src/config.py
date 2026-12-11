"""
Proje yapılandırma sabitleri, dosya yolları ve öznitelik tanımları.
Tüm modüller ortak yolları, rastgelelik tohumunu ve şema sabitlerini buradan alır.
"""

from pathlib import Path

# Temel dizin yolları
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = PROJECT_ROOT / "Datasets"
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
DOCS_DIR = PROJECT_ROOT / "Docs"

# Ham veri seti yolları (yalnızca ilk ETL aktarımı için kullanılır)
CARDIO_RAW_CSV = DATASETS_DIR / "cardio_train.csv"
DIABETES_RAW_CSV = DATASETS_DIR / "diabetes_prediction_dataset.csv"

# İlişkisel SQLite veritabanı yolu
DB_PATH = DATA_DIR / "saglik_risk.db"

# Tekrarlanabilirlik ve veri bölünme sabitleri
RANDOM_STATE = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Desteklenen hastalık görevleri
TASK_CARDIO = "cardiovascular"
TASK_DIABETES = "diabetes"
VALID_TASKS = (TASK_CARDIO, TASK_DIABETES)

# Kardiyovasküler görev için model öznitelikleri ve hedef kolon
CARDIO_NUMERIC_FEATURES = [
    "age",
    "height_cm",
    "weight_kg",
    "bmi",
    "ap_hi",
    "ap_lo",
    "pulse_pressure",
]
CARDIO_CATEGORICAL_FEATURES = [
    "sex",
    "cholesterol",
    "glucose_cat",
    "smoke",
    "alco",
    "active",
]
CARDIO_ALL_FEATURES = CARDIO_NUMERIC_FEATURES + CARDIO_CATEGORICAL_FEATURES
CARDIO_TARGET = "target_label"

# Diyabet görevi için model öznitelikleri ve hedef kolon
DIABETES_NUMERIC_FEATURES = [
    "age",
    "bmi",
    "hba1c_level",
    "blood_glucose_level",
]
DIABETES_CATEGORICAL_FEATURES = [
    "sex",
    "hypertension",
    "heart_disease",
    "smoking_history",
]
DIABETES_ALL_FEATURES = DIABETES_NUMERIC_FEATURES + DIABETES_CATEGORICAL_FEATURES
DIABETES_TARGET = "target_label"

# Öznitelik kümeleri (model_runs.feature_set kolonu)
# 'full': tüm öznitelikler (karar destek arayüzünde kullanılan ana modeller)
# 'no_glycemic': Diyabet ablasyon deneyi - HbA1c ve kan şekeri çıkarılmış modeller.
#   Veri setinde diyabet etiketi büyük ölçüde bu iki tanı kriterinden türetildiği için
#   (HbA1c >= 7 veya glikoz >= 220 olan tüm hastalar diyabetik), bu deney modelin
#   tanı kriterlerine bakmadan ne kadar risk öngörebildiğini ölçer.
FEATURE_SET_FULL = "full"
FEATURE_SET_NO_GLYCEMIC = "no_glycemic"
DIABETES_GLYCEMIC_FEATURES = ["hba1c_level", "blood_glucose_level"]

# Risk seviyesi eşikleri (olasılık bazlı karar destek sınıflandırması)
RISK_THRESHOLDS = {
    "low": 0.35,       # < 0.35: Düşük Risk
    "moderate": 0.65,  # 0.35 - 0.65: Orta Risk; >= 0.65: Yüksek Risk
}


def classify_risk_level(probability: float) -> str:
    """Tahmin olasılığını insan tarafından okunabilir risk seviyesine dönüştürür."""
    if probability < RISK_THRESHOLDS["low"]:
        return "Düşük"
    if probability < RISK_THRESHOLDS["moderate"]:
        return "Orta"
    return "Yüksek"
