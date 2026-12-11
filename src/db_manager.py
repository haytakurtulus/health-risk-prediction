"""
İlişkisel SQLite veritabanı yönetimi (şema oluşturma, CRUD, model metrik ve tahmin loglama).
Tüm bağlantılarda yabancı anahtar kısıtları (PRAGMA foreign_keys = ON) zorunlu tutulur.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Generator

import pandas as pd

from src.config import DB_PATH, TASK_CARDIO, TASK_DIABETES


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS patients (
    patient_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    age          REAL    NOT NULL CHECK (age >= 0 AND age <= 120),
    sex          TEXT    NOT NULL CHECK (sex IN ('Female', 'Male', 'Other')),
    data_source  TEXT    NOT NULL,
    created_at   TEXT    NOT NULL DEFAULT (datetime('now', 'localtime'))
);

CREATE TABLE IF NOT EXISTS cardio_records (
    record_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id      INTEGER NOT NULL,
    dataset_split   TEXT    NOT NULL CHECK (dataset_split IN ('train', 'val', 'test', 'live')),
    height_cm       REAL    NOT NULL CHECK (height_cm BETWEEN 100 AND 250),
    weight_kg       REAL    NOT NULL CHECK (weight_kg BETWEEN 25 AND 250),
    bmi             REAL    NOT NULL CHECK (bmi BETWEEN 10 AND 90),
    ap_hi           INTEGER NOT NULL CHECK (ap_hi BETWEEN 60 AND 260),
    ap_lo           INTEGER NOT NULL CHECK (ap_lo BETWEEN 35 AND 180),
    pulse_pressure  INTEGER NOT NULL CHECK (pulse_pressure >= 0),
    cholesterol     INTEGER NOT NULL CHECK (cholesterol IN (1, 2, 3)),
    glucose_cat     INTEGER NOT NULL CHECK (glucose_cat IN (1, 2, 3)),
    smoke           INTEGER NOT NULL CHECK (smoke IN (0, 1)),
    alco            INTEGER NOT NULL CHECK (alco IN (0, 1)),
    active          INTEGER NOT NULL CHECK (active IN (0, 1)),
    target_label    INTEGER CHECK (target_label IN (0, 1)),
    recorded_at     TEXT    NOT NULL DEFAULT (datetime('now', 'localtime')),
    FOREIGN KEY (patient_id) REFERENCES patients(patient_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS diabetes_records (
    record_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id           INTEGER NOT NULL,
    dataset_split        TEXT    NOT NULL CHECK (dataset_split IN ('train', 'val', 'test', 'live')),
    hypertension         INTEGER NOT NULL CHECK (hypertension IN (0, 1)),
    heart_disease        INTEGER NOT NULL CHECK (heart_disease IN (0, 1)),
    smoking_history      TEXT    NOT NULL,
    bmi                  REAL    NOT NULL CHECK (bmi BETWEEN 10 AND 100),
    hba1c_level          REAL    NOT NULL CHECK (hba1c_level BETWEEN 2.0 AND 20.0),
    blood_glucose_level  REAL    NOT NULL CHECK (blood_glucose_level BETWEEN 40 AND 600),
    target_label         INTEGER CHECK (target_label IN (0, 1)),
    recorded_at          TEXT    NOT NULL DEFAULT (datetime('now', 'localtime')),
    FOREIGN KEY (patient_id) REFERENCES patients(patient_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS model_runs (
    run_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    task_type         TEXT    NOT NULL CHECK (task_type IN ('cardiovascular', 'diabetes')),
    model_name        TEXT    NOT NULL,
    model_version     TEXT    NOT NULL,
    feature_set       TEXT    NOT NULL DEFAULT 'full' CHECK (feature_set IN ('full', 'no_glycemic')),
    best_params_json  TEXT    NOT NULL,
    split_evaluated   TEXT    NOT NULL CHECK (split_evaluated IN ('val', 'test')),
    decision_threshold REAL   NOT NULL CHECK (decision_threshold > 0.0 AND decision_threshold < 1.0),
    accuracy          REAL    NOT NULL,
    precision_score   REAL    NOT NULL,
    recall_score      REAL    NOT NULL,
    f1_score          REAL    NOT NULL,
    roc_auc           REAL    NOT NULL,
    brier_score       REAL    NOT NULL,
    training_seconds  REAL,
    model_path        TEXT    NOT NULL,
    is_best           INTEGER NOT NULL DEFAULT 0 CHECK (is_best IN (0, 1)),
    is_active         INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1)),
    trained_at        TEXT    NOT NULL DEFAULT (datetime('now', 'localtime'))
);

CREATE TABLE IF NOT EXISTS predictions (
    prediction_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id              INTEGER NOT NULL,
    cardio_record_id        INTEGER,
    diabetes_record_id      INTEGER,
    run_id                  INTEGER NOT NULL,
    task_type               TEXT    NOT NULL CHECK (task_type IN ('cardiovascular', 'diabetes')),
    predicted_class         INTEGER NOT NULL CHECK (predicted_class IN (0, 1)),
    risk_probability        REAL    NOT NULL CHECK (risk_probability >= 0.0 AND risk_probability <= 1.0),
    risk_level              TEXT    NOT NULL,
    shap_top_features_json  TEXT,
    predicted_at            TEXT    NOT NULL DEFAULT (datetime('now', 'localtime')),
    FOREIGN KEY (patient_id) REFERENCES patients(patient_id) ON DELETE CASCADE,
    FOREIGN KEY (cardio_record_id) REFERENCES cardio_records(record_id) ON DELETE CASCADE,
    FOREIGN KEY (diabetes_record_id) REFERENCES diabetes_records(record_id) ON DELETE CASCADE,
    FOREIGN KEY (run_id) REFERENCES model_runs(run_id) ON DELETE RESTRICT,
    CHECK (
        (task_type = 'cardiovascular' AND cardio_record_id IS NOT NULL AND diabetes_record_id IS NULL)
        OR
        (task_type = 'diabetes' AND diabetes_record_id IS NOT NULL AND cardio_record_id IS NULL)
    )
);

-- Sorgu performansı için indeksler
CREATE INDEX IF NOT EXISTS idx_patients_source ON patients(data_source);
CREATE INDEX IF NOT EXISTS idx_cardio_split ON cardio_records(dataset_split);
CREATE INDEX IF NOT EXISTS idx_cardio_patient ON cardio_records(patient_id);
CREATE INDEX IF NOT EXISTS idx_diabetes_split ON diabetes_records(dataset_split);
CREATE INDEX IF NOT EXISTS idx_diabetes_patient ON diabetes_records(patient_id);
CREATE INDEX IF NOT EXISTS idx_model_runs_task ON model_runs(task_type, split_evaluated, is_active);
CREATE INDEX IF NOT EXISTS idx_predictions_task ON predictions(task_type, predicted_at);
"""


@contextmanager
def get_connection(db_path: Path = DB_PATH) -> Generator[sqlite3.Connection, None, None]:
    """Yabancı anahtar kısıtları aktif bir SQLite bağlantısı döndürür."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


@contextmanager
def get_readonly_connection(db_path: Path = DB_PATH) -> Generator[sqlite3.Connection, None, None]:
    """
    Salt-okunur SQLite bağlantısı döndürür. Arayüzdeki serbest SQL editörü bu bağlantıyı
    kullanır; böylece yanlışlıkla veya kötü niyetle veri değiştiren sorgular çalışamaz.
    """
    conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def init_db(db_path: Path = DB_PATH, reset: bool = False) -> None:
    """Veritabanı şemasını oluşturur; reset=True ise mevcut veritabanını sıfırlar."""
    if reset and db_path.exists():
        db_path.unlink()
    with get_connection(db_path) as conn:
        conn.executescript(SCHEMA_SQL)


def fetch_dataset_by_split(
    task_type: str,
    split: str | None = None,
    db_path: Path = DB_PATH,
) -> pd.DataFrame:
    """
    Verilen hastalık görevi ve dataset_split ('train', 'val', 'test', 'live' veya None=tümü)
    için hasta ve klinik kayıtları SQL JOIN ile DataFrame olarak döndürür.
    """
    if task_type == TASK_CARDIO:
        base_query = """
            SELECT
                p.patient_id,
                p.age,
                p.sex,
                p.data_source,
                c.record_id,
                c.dataset_split,
                c.height_cm,
                c.weight_kg,
                c.bmi,
                c.ap_hi,
                c.ap_lo,
                c.pulse_pressure,
                c.cholesterol,
                c.glucose_cat,
                c.smoke,
                c.alco,
                c.active,
                c.target_label,
                c.recorded_at
            FROM cardio_records c
            INNER JOIN patients p ON c.patient_id = p.patient_id
        """
        split_col = "c.dataset_split"
    elif task_type == TASK_DIABETES:
        base_query = """
            SELECT
                p.patient_id,
                p.age,
                p.sex,
                p.data_source,
                d.record_id,
                d.dataset_split,
                d.hypertension,
                d.heart_disease,
                d.smoking_history,
                d.bmi,
                d.hba1c_level,
                d.blood_glucose_level,
                d.target_label,
                d.recorded_at
            FROM diabetes_records d
            INNER JOIN patients p ON d.patient_id = p.patient_id
        """
        split_col = "d.dataset_split"
    else:
        raise ValueError(f"Geçersiz görev türü: {task_type}")

    params: tuple[Any, ...] = ()
    if split is not None:
        base_query += f" WHERE {split_col} = ?"
        params = (split,)

    with get_connection(db_path) as conn:
        return pd.read_sql_query(base_query, conn, params=params)


def fetch_best_model_run(task_type: str, db_path: Path = DB_PATH) -> dict[str, Any] | None:
    """
    Aktif (son eğitim oturumuna ait), tüm öznitelikleri kullanan ve Validation ROC-AUC'ye göre
    en iyi seçilmiş modelin test kaydını döndürür. Model yoksa None döner.
    """
    query = """
        SELECT run_id, model_name, model_version, model_path, decision_threshold,
               roc_auc, f1_score, accuracy, brier_score
        FROM model_runs
        WHERE task_type = ? AND split_evaluated = 'test'
          AND is_best = 1 AND is_active = 1 AND feature_set = 'full'
        ORDER BY run_id DESC
        LIMIT 1
    """
    with get_connection(db_path) as conn:
        row = conn.execute(query, (task_type,)).fetchone()
    return dict(row) if row is not None else None


def fetch_training_ranges(task_type: str, db_path: Path = DB_PATH) -> dict[str, tuple[float, float]]:
    """
    Eğitim (train) kümesindeki sayısal özniteliklerin min/max değerlerini SQL ile döndürür.
    Arayüz, bu aralığın dışındaki girdiler için 'model bu bölgede güvenilir değil' uyarısı verir.
    """
    if task_type == TASK_CARDIO:
        cols = {
            "age": "p.age", "height_cm": "c.height_cm", "weight_kg": "c.weight_kg",
            "bmi": "c.bmi", "ap_hi": "c.ap_hi", "ap_lo": "c.ap_lo",
        }
        from_sql = "FROM cardio_records c INNER JOIN patients p ON c.patient_id = p.patient_id WHERE c.dataset_split = 'train'"
    elif task_type == TASK_DIABETES:
        cols = {
            "age": "p.age", "bmi": "d.bmi", "hba1c_level": "d.hba1c_level",
            "blood_glucose_level": "d.blood_glucose_level",
        }
        from_sql = "FROM diabetes_records d INNER JOIN patients p ON d.patient_id = p.patient_id WHERE d.dataset_split = 'train'"
    else:
        raise ValueError(f"Geçersiz görev türü: {task_type}")

    select_parts = ", ".join(f"MIN({expr}) AS {name}_min, MAX({expr}) AS {name}_max" for name, expr in cols.items())
    with get_connection(db_path) as conn:
        row = conn.execute(f"SELECT {select_parts} {from_sql}").fetchone()
    return {name: (float(row[f"{name}_min"]), float(row[f"{name}_max"])) for name in cols}


def log_model_run(
    task_type: str,
    model_name: str,
    model_version: str,
    best_params: dict[str, Any],
    split_evaluated: str,
    decision_threshold: float,
    metrics: dict[str, float],
    model_path: str,
    training_seconds: float | None = None,
    feature_set: str = "full",
    db_path: Path = DB_PATH,
) -> int:
    """Eğitilen modelin hiperparametre, karar eşiği ve performans metriklerini model_runs tablosuna yazar."""
    sql = """
        INSERT INTO model_runs (
            task_type, model_name, model_version, feature_set, best_params_json,
            split_evaluated, decision_threshold, accuracy, precision_score, recall_score,
            f1_score, roc_auc, brier_score, training_seconds, model_path, is_best, is_active
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 1)
    """
    with get_connection(db_path) as conn:
        cur = conn.execute(
            sql,
            (
                task_type,
                model_name,
                model_version,
                feature_set,
                json.dumps(best_params, ensure_ascii=False, default=str),
                split_evaluated,
                float(decision_threshold),
                float(metrics["accuracy"]),
                float(metrics["precision"]),
                float(metrics["recall"]),
                float(metrics["f1"]),
                float(metrics["roc_auc"]),
                float(metrics["brier"]),
                float(training_seconds) if training_seconds is not None else None,
                model_path,
            ),
        )
        return int(cur.lastrowid)


def insert_live_cardio_patient_and_prediction(
    patient_data: dict[str, Any],
    record_data: dict[str, Any],
    run_id: int,
    predicted_class: int,
    risk_probability: float,
    risk_level: str,
    shap_top_features: list[dict[str, Any]] | None = None,
    db_path: Path = DB_PATH,
) -> tuple[int, int, int]:
    """Arayüzden girilen yeni kardiyovasküler hastayı ve tahmin sonucunu atomik olarak kaydeder."""
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO patients (age, sex, data_source) VALUES (?, ?, ?)",
            (
                float(patient_data["age"]),
                str(patient_data["sex"]),
                str(patient_data.get("data_source", "live_ui")),
            ),
        )
        patient_id = int(cur.lastrowid)

        cur = conn.execute(
            """
            INSERT INTO cardio_records (
                patient_id, dataset_split, height_cm, weight_kg, bmi,
                ap_hi, ap_lo, pulse_pressure, cholesterol, glucose_cat,
                smoke, alco, active, target_label
            )
            VALUES (?, 'live', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
            """,
            (
                patient_id,
                float(record_data["height_cm"]),
                float(record_data["weight_kg"]),
                float(record_data["bmi"]),
                int(record_data["ap_hi"]),
                int(record_data["ap_lo"]),
                int(record_data["pulse_pressure"]),
                int(record_data["cholesterol"]),
                int(record_data["glucose_cat"]),
                int(record_data["smoke"]),
                int(record_data["alco"]),
                int(record_data["active"]),
            ),
        )
        record_id = int(cur.lastrowid)

        cur = conn.execute(
            """
            INSERT INTO predictions (
                patient_id, cardio_record_id, diabetes_record_id, run_id,
                task_type, predicted_class, risk_probability, risk_level,
                shap_top_features_json
            )
            VALUES (?, ?, NULL, ?, 'cardiovascular', ?, ?, ?, ?)
            """,
            (
                patient_id,
                record_id,
                int(run_id),
                int(predicted_class),
                float(risk_probability),
                str(risk_level),
                json.dumps(shap_top_features or [], ensure_ascii=False),
            ),
        )
        prediction_id = int(cur.lastrowid)
        return patient_id, record_id, prediction_id


def insert_live_diabetes_patient_and_prediction(
    patient_data: dict[str, Any],
    record_data: dict[str, Any],
    run_id: int,
    predicted_class: int,
    risk_probability: float,
    risk_level: str,
    shap_top_features: list[dict[str, Any]] | None = None,
    db_path: Path = DB_PATH,
) -> tuple[int, int, int]:
    """Arayüzden girilen yeni diyabet hastasını ve tahmin sonucunu atomik olarak kaydeder."""
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO patients (age, sex, data_source) VALUES (?, ?, ?)",
            (
                float(patient_data["age"]),
                str(patient_data["sex"]),
                str(patient_data.get("data_source", "live_ui")),
            ),
        )
        patient_id = int(cur.lastrowid)

        cur = conn.execute(
            """
            INSERT INTO diabetes_records (
                patient_id, dataset_split, hypertension, heart_disease,
                smoking_history, bmi, hba1c_level, blood_glucose_level, target_label
            )
            VALUES (?, 'live', ?, ?, ?, ?, ?, ?, NULL)
            """,
            (
                patient_id,
                int(record_data["hypertension"]),
                int(record_data["heart_disease"]),
                str(record_data["smoking_history"]),
                float(record_data["bmi"]),
                float(record_data["hba1c_level"]),
                float(record_data["blood_glucose_level"]),
            ),
        )
        record_id = int(cur.lastrowid)

        cur = conn.execute(
            """
            INSERT INTO predictions (
                patient_id, cardio_record_id, diabetes_record_id, run_id,
                task_type, predicted_class, risk_probability, risk_level,
                shap_top_features_json
            )
            VALUES (?, NULL, ?, ?, 'diabetes', ?, ?, ?, ?)
            """,
            (
                patient_id,
                record_id,
                int(run_id),
                int(predicted_class),
                float(risk_probability),
                str(risk_level),
                json.dumps(shap_top_features or [], ensure_ascii=False),
            ),
        )
        prediction_id = int(cur.lastrowid)
        return patient_id, record_id, prediction_id


def get_table_summary(db_path: Path = DB_PATH) -> dict[str, int]:
    """Veritabanındaki tüm tabloların satır sayılarını döndürür."""
    tables = [
        "patients",
        "cardio_records",
        "diabetes_records",
        "model_runs",
        "predictions",
    ]
    summary: dict[str, int] = {}
    with get_connection(db_path) as conn:
        for table in tables:
            row = conn.execute(f"SELECT COUNT(*) AS cnt FROM {table}").fetchone()
            summary[table] = int(row["cnt"])
    return summary
