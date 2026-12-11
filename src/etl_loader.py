"""
ETL (Extract-Transform-Load) Betiği.
Ham CSV veri setlerini (yalnızca ilk kurulumda) okur, klinik/fizyolojik kurallara göre
temizler, veri sızıntısını önlemek için tekrarlı satırları kaldırır, stratified
Train (%70) / Validation (%15) / Test (%15) bölünmelerini sabitler ve ilişkisel
SQLite veritabanına (data/saglik_risk.db) yükler.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    CARDIO_RAW_CSV,
    DB_PATH,
    DIABETES_RAW_CSV,
    MODELS_DIR,
    RANDOM_STATE,
    TEST_RATIO,
    VAL_RATIO,
)
from src.db_manager import get_connection, get_table_summary, init_db


def assign_stratified_splits(df: pd.DataFrame, target_col: str) -> pd.Series:
    """
    Veri setini hedef sınıfa göre stratified olarak %70 train, %15 val, %15 test
    şeklinde etiketler. Tüm modeller bu sabit SQL bölünmesini kullanır.
    """
    indices = np.arange(len(df))
    y = df[target_col].values

    val_test_ratio = VAL_RATIO + TEST_RATIO
    train_idx, temp_idx, _, y_temp = train_test_split(
        indices,
        y,
        test_size=val_test_ratio,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    relative_test_ratio = TEST_RATIO / val_test_ratio
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=relative_test_ratio,
        random_state=RANDOM_STATE,
        stratify=y_temp,
    )

    splits = pd.Series(index=df.index, dtype="object")
    splits.iloc[train_idx] = "train"
    splits.iloc[val_idx] = "val"
    splits.iloc[test_idx] = "test"
    return splits


def clean_cardio_data() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Kardiyovasküler veri setini okur, temizler ve klinik öznitelikler türetir."""
    raw = pd.read_csv(CARDIO_RAW_CSV, sep=";")
    stats: dict[str, Any] = {"raw_rows": int(len(raw))}

    # 1. id kolonunu çıkar ve birebir tekrarlı satırları temizle
    df = raw.drop(columns=["id"]).drop_duplicates().copy()
    stats["after_dedup"] = int(len(df))
    stats["duplicates_removed"] = stats["raw_rows"] - stats["after_dedup"]

    # 2. Yaşı günden yıla, cinsiyeti standart metne çevir (1=Female, 2=Male)
    df["age"] = (df["age"] / 365.25).round(1)
    df["sex"] = df["gender"].map({1: "Female", 2: "Male"})

    # 3. Fizyolojik / klinik aralık filtresi
    valid_mask = (
        df["ap_hi"].between(60, 250)
        & df["ap_lo"].between(40, 180)
        & (df["ap_hi"] > df["ap_lo"])
        & df["height"].between(120, 220)
        & df["weight"].between(30, 200)
    )
    df = df.loc[valid_mask].copy()
    stats["after_clinical_filter"] = int(len(df))
    stats["outliers_removed"] = stats["after_dedup"] - stats["after_clinical_filter"]

    # 4. Klinik türetilmiş öznitelikler: BMI ve Nabız Basıncı
    df["bmi"] = (df["weight"] / ((df["height"] / 100.0) ** 2)).round(2)
    df["pulse_pressure"] = (df["ap_hi"] - df["ap_lo"]).astype(int)

    # Aşırı uç BMI değerlerini kontrol et
    bmi_mask = df["bmi"].between(12.0, 70.0)
    bmi_removed = int((~bmi_mask).sum())
    df = df.loc[bmi_mask].copy()
    stats["bmi_outliers_removed"] = bmi_removed
    stats["final_rows"] = int(len(df))

    # 5. Kolon adlarını şema ile hizala
    df = df.rename(
        columns={
            "height": "height_cm",
            "weight": "weight_kg",
            "gluc": "glucose_cat",
            "cardio": "target_label",
        }
    )

    # 6. Stratified Train / Val / Test etiketlemesi
    df["dataset_split"] = assign_stratified_splits(df, "target_label")
    stats["split_counts"] = df["dataset_split"].value_counts().to_dict()
    stats["target_counts"] = df["target_label"].value_counts().to_dict()
    return df, stats


def clean_diabetes_data() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Diyabet veri setini okur, tekrarlı kayıtları temizler ve şemaya hizalar."""
    raw = pd.read_csv(DIABETES_RAW_CSV)
    stats: dict[str, Any] = {"raw_rows": int(len(raw))}

    # 1. Birebir tekrarlı satırları temizle (train/test arası veri sızıntısını önler)
    df = raw.drop_duplicates().copy()
    stats["after_dedup"] = int(len(df))
    stats["duplicates_removed"] = stats["raw_rows"] - stats["after_dedup"]

    # 2. Kolon adlarını şema ile hizala
    df = df.rename(
        columns={
            "gender": "sex",
            "HbA1c_level": "hba1c_level",
            "diabetes": "target_label",
        }
    )
    df["age"] = df["age"].round(2)
    df["bmi"] = df["bmi"].round(2)
    df["hba1c_level"] = df["hba1c_level"].round(2)
    df["blood_glucose_level"] = df["blood_glucose_level"].round(2)

    stats["final_rows"] = int(len(df))

    # 3. Stratified Train / Val / Test etiketlemesi
    df["dataset_split"] = assign_stratified_splits(df, "target_label")
    stats["split_counts"] = df["dataset_split"].value_counts().to_dict()
    stats["target_counts"] = df["target_label"].value_counts().to_dict()
    return df, stats


def remove_stale_model_artifacts() -> int:
    """
    Veritabanı sıfırlandığında model_runs kayıtları da silinir ve bölünmeler yeniden oluşturulur;
    bu nedenle eski model dosyaları hem sahipsiz hem de yeni test kümesiyle uyumsuz kalır.
    Bu fonksiyon models/ altındaki eski .joblib ve özet JSON dosyalarını temizler.
    """
    removed = 0
    if MODELS_DIR.exists():
        for pattern in ("*.joblib", "*_eval_artifacts.json", "*_shap_summary.json"):
            for path in MODELS_DIR.glob(pattern):
                path.unlink()
                removed += 1
    return removed


def load_into_sqlite(cardio_df: pd.DataFrame, diabetes_df: pd.DataFrame) -> None:
    """Temizlenmiş veri setlerini ilişkisel SQLite tablolarına atomik olarak yükler."""
    init_db(DB_PATH, reset=True)
    removed = remove_stale_model_artifacts()
    if removed:
        print(f"  Eski model dosyaları temizlendi ({removed} dosya). Modelleri yeniden eğitin: python -m src.train_evaluate")

    with get_connection(DB_PATH) as conn:
        # 1. Kardiyovasküler hastalar ve kayıtlar (patient_id 1..N)
        n_cardio = len(cardio_df)
        cardio_patient_ids = np.arange(1, n_cardio + 1)

        cardio_patients_rows = list(
            zip(
                cardio_patient_ids.tolist(),
                cardio_df["age"].tolist(),
                cardio_df["sex"].tolist(),
                ["benchmark_cardio"] * n_cardio,
            )
        )
        conn.executemany(
            "INSERT INTO patients (patient_id, age, sex, data_source) VALUES (?, ?, ?, ?)",
            cardio_patients_rows,
        )

        cardio_records_rows = list(
            zip(
                cardio_patient_ids.tolist(),
                cardio_df["dataset_split"].tolist(),
                cardio_df["height_cm"].tolist(),
                cardio_df["weight_kg"].tolist(),
                cardio_df["bmi"].tolist(),
                cardio_df["ap_hi"].astype(int).tolist(),
                cardio_df["ap_lo"].astype(int).tolist(),
                cardio_df["pulse_pressure"].astype(int).tolist(),
                cardio_df["cholesterol"].astype(int).tolist(),
                cardio_df["glucose_cat"].astype(int).tolist(),
                cardio_df["smoke"].astype(int).tolist(),
                cardio_df["alco"].astype(int).tolist(),
                cardio_df["active"].astype(int).tolist(),
                cardio_df["target_label"].astype(int).tolist(),
            )
        )
        conn.executemany(
            """
            INSERT INTO cardio_records (
                patient_id, dataset_split, height_cm, weight_kg, bmi,
                ap_hi, ap_lo, pulse_pressure, cholesterol, glucose_cat,
                smoke, alco, active, target_label
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            cardio_records_rows,
        )

        # 2. Diyabet hastaları ve kayıtlar (patient_id N+1..N+M)
        n_diabetes = len(diabetes_df)
        diabetes_patient_ids = np.arange(n_cardio + 1, n_cardio + n_diabetes + 1)

        diabetes_patients_rows = list(
            zip(
                diabetes_patient_ids.tolist(),
                diabetes_df["age"].tolist(),
                diabetes_df["sex"].tolist(),
                ["benchmark_diabetes"] * n_diabetes,
            )
        )
        conn.executemany(
            "INSERT INTO patients (patient_id, age, sex, data_source) VALUES (?, ?, ?, ?)",
            diabetes_patients_rows,
        )

        diabetes_records_rows = list(
            zip(
                diabetes_patient_ids.tolist(),
                diabetes_df["dataset_split"].tolist(),
                diabetes_df["hypertension"].astype(int).tolist(),
                diabetes_df["heart_disease"].astype(int).tolist(),
                diabetes_df["smoking_history"].tolist(),
                diabetes_df["bmi"].tolist(),
                diabetes_df["hba1c_level"].tolist(),
                diabetes_df["blood_glucose_level"].tolist(),
                diabetes_df["target_label"].astype(int).tolist(),
            )
        )
        conn.executemany(
            """
            INSERT INTO diabetes_records (
                patient_id, dataset_split, hypertension, heart_disease,
                smoking_history, bmi, hba1c_level, blood_glucose_level, target_label
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            diabetes_records_rows,
        )


def main() -> None:
    t0 = time.perf_counter()
    print("[ETL] Kardiyovasküler veri seti temizleniyor...")
    cardio_df, cardio_stats = clean_cardio_data()
    print("  Kardiyovasküler özet:", cardio_stats)

    print("[ETL] Diyabet veri seti temizleniyor...")
    diabetes_df, diabetes_stats = clean_diabetes_data()
    print("  Diyabet özet:", diabetes_stats)

    print(f"[ETL] SQLite veritabanına yükleniyor: {DB_PATH}")
    load_into_sqlite(cardio_df, diabetes_df)

    elapsed = time.perf_counter() - t0
    summary = get_table_summary(DB_PATH)
    print(f"[ETL] Tamamlandı ({elapsed:.2f} sn). Tablo satır sayıları:")
    for table, cnt in summary.items():
        print(f"  - {table}: {cnt:,}")


if __name__ == "__main__":
    main()
