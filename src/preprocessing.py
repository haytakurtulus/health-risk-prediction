"""
SQL tabanlı veri çekme ve veri sızıntısız (data-leakage-free) ön işleme modülü.
Tüm veriler yalnızca SQLite veritabanından (data/saglik_risk.db) SQL sorguları ile çekilir.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CARDIO_ALL_FEATURES,
    CARDIO_CATEGORICAL_FEATURES,
    CARDIO_NUMERIC_FEATURES,
    CARDIO_TARGET,
    DIABETES_ALL_FEATURES,
    DIABETES_CATEGORICAL_FEATURES,
    DIABETES_NUMERIC_FEATURES,
    DIABETES_TARGET,
    TASK_CARDIO,
    TASK_DIABETES,
)
from src.db_manager import fetch_dataset_by_split


@dataclass
class TaskSplits:
    """Bir hastalık görevi için veritabanından çekilen sabit Train/Val/Test bölünmeleri."""

    task_type: str
    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series


def get_task_feature_spec(task_type: str) -> tuple[list[str], list[str], list[str], str]:
    """Görev türüne göre (sayısal, kategorik, tüm öznitelikler, hedef) listelerini döndürür."""
    if task_type == TASK_CARDIO:
        return (
            CARDIO_NUMERIC_FEATURES,
            CARDIO_CATEGORICAL_FEATURES,
            CARDIO_ALL_FEATURES,
            CARDIO_TARGET,
        )
    if task_type == TASK_DIABETES:
        return (
            DIABETES_NUMERIC_FEATURES,
            DIABETES_CATEGORICAL_FEATURES,
            DIABETES_ALL_FEATURES,
            DIABETES_TARGET,
        )
    raise ValueError(f"Desteklenmeyen görev türü: {task_type}")


def load_task_splits(task_type: str) -> TaskSplits:
    """
    Verilen görev için sabitlenmiş 'train', 'val' ve 'test' kümelerini
    doğrudan SQLite veritabanından SQL JOIN sorgusu ile çeker.
    """
    _, _, all_features, target_col = get_task_feature_spec(task_type)

    train_df = fetch_dataset_by_split(task_type, "train")
    val_df = fetch_dataset_by_split(task_type, "val")
    test_df = fetch_dataset_by_split(task_type, "test")

    return TaskSplits(
        task_type=task_type,
        X_train=train_df[all_features].copy(),
        y_train=train_df[target_col].astype(int).copy(),
        X_val=val_df[all_features].copy(),
        y_val=val_df[target_col].astype(int).copy(),
        X_test=test_df[all_features].copy(),
        y_test=test_df[target_col].astype(int).copy(),
    )


def build_preprocessor(
    task_type: str,
    exclude_features: list[str] | None = None,
) -> ColumnTransformer:
    """
    Veri sızıntısını önlemek için Pipeline içinde kullanılacak ColumnTransformer döndürür.
    Sayısal alanlara medyan doldurma + StandardScaler, kategorik alanlara
    en sık değer doldurma + OneHotEncoder uygulanır.
    exclude_features: Ablasyon deneyinde modele verilmeyecek öznitelikler (remainder='drop').
    """
    num_cols, cat_cols, _, _ = get_task_feature_spec(task_type)
    excluded = set(exclude_features or [])
    num_cols = [c for c in num_cols if c not in excluded]
    cat_cols = [c for c in cat_cols if c not in excluded]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def map_to_original_feature(transformed_name: str, task_type: str) -> str:
    """
    One-hot sonrası kolon adını (örn. 'cholesterol_2', 'smoking_history_No Info')
    ait olduğu orijinal klinik özniteliğe (örn. 'cholesterol') eşler.
    """
    num_cols, cat_cols, _, _ = get_task_feature_spec(task_type)
    if transformed_name in num_cols:
        return transformed_name
    # Uzun adlar önce denenir (örn. 'smoking_history' öneki 'smoke' ile karışmasın)
    for col in sorted(cat_cols, key=len, reverse=True):
        if transformed_name.startswith(f"{col}_"):
            return col
    return transformed_name
