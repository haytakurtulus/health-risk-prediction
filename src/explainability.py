"""
Açıklanabilir Yapay Zeka (SHAP) Modülü.
Veritabanında (model_runs, is_best = 1) en iyi olarak işaretlenen model üzerinde:
  1) Global SHAP analizleri (beeswarm summary plot, mean |SHAP| bar plot, JSON özet)
  2) Tekil hasta bazlı Lokal SHAP açıklamaları (veritabanı predictions logu + görselleştirme)
üretir. Tüm veriler SQLite veritabanından SQL sorguları ile çekilir.

Model türüne göre uygun SHAP açıklayıcısı seçilir:
  * XGBoost            -> TreeExplainer  (çıktı birimi: log-odds)
  * Random Forest      -> TreeExplainer  (çıktı birimi: olasılık)
  * Logistic Regression-> LinearExplainer (çıktı birimi: log-odds)
  * Diğer (Kalibre SVM)-> Permutation Explainer (çıktı birimi: olasılık)
"""

from __future__ import annotations

import json
from typing import Any, Callable

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import (
    DOCS_DIR,
    MODELS_DIR,
    PROJECT_ROOT,
    RANDOM_STATE,
    TASK_CARDIO,
    VALID_TASKS,
)
from src.db_manager import fetch_best_model_run, fetch_dataset_by_split
from src.preprocessing import (
    get_task_feature_spec,
    load_task_splits,
    map_to_original_feature,
)

FIGURES_DIR = DOCS_DIR / "figures"
BACKGROUND_SIZE = 100

# Orijinal klinik özniteliklerin Türkçe adları (lokal açıklamalar için)
FEATURE_NAMES_TR: dict[str, str] = {
    "age": "Yaş (yıl)",
    "height_cm": "Boy (cm)",
    "weight_kg": "Kilo (kg)",
    "bmi": "BMI",
    "ap_hi": "Sistolik Tansiyon",
    "ap_lo": "Diyastolik Tansiyon",
    "pulse_pressure": "Nabız Basıncı",
    "sex": "Cinsiyet",
    "cholesterol": "Kolesterol",
    "glucose_cat": "Glikoz",
    "smoke": "Sigara",
    "alco": "Alkol",
    "active": "Fiziksel Aktivite",
    "hba1c_level": "HbA1c (%)",
    "blood_glucose_level": "Kan Şekeri (mg/dL)",
    "hypertension": "Hipertansiyon",
    "heart_disease": "Kalp Hastalığı Öyküsü",
    "smoking_history": "Sigara Geçmişi",
}

# Kategorik kodların Türkçe karşılıkları
CATEGORY_VALUES_TR: dict[str, dict[Any, str]] = {
    "sex": {"Female": "Kadın", "Male": "Erkek", "Other": "Diğer"},
    "cholesterol": {1: "Normal", 2: "Normalin Üstü", 3: "Yüksek"},
    "glucose_cat": {1: "Normal", 2: "Normalin Üstü", 3: "Yüksek"},
    "smoke": {0: "Hayır", 1: "Evet"},
    "alco": {0: "Hayır", 1: "Evet"},
    "active": {0: "Hayır", 1: "Evet"},
    "hypertension": {0: "Yok", 1: "Var"},
    "heart_disease": {0: "Yok", 1: "Var"},
    "smoking_history": {
        "never": "Hiç İçmedi",
        "former": "Bıraktı",
        "current": "Aktif İçici",
        "not current": "Şu An İçmiyor",
        "ever": "Geçmişte İçti",
        "No Info": "Bilgi Yok",
    },
}


def humanize_transformed_name(raw_name: str, task_type: str) -> str:
    """One-hot veya sayısal kolon adını Türkçe etikete çevirir (global grafikler için)."""
    original = map_to_original_feature(raw_name, task_type)
    base = FEATURE_NAMES_TR.get(original, original)
    if original == raw_name:
        return base
    code = raw_name[len(original) + 1:]
    mapping = CATEGORY_VALUES_TR.get(original, {})
    key: Any = int(code) if code.lstrip("-").isdigit() else code
    return f"{base}: {mapping.get(key, code)}"


def format_patient_value(feature: str, value: Any) -> str:
    """Hastanın öznitelik değerini okunabilir metne çevirir."""
    if feature in CATEGORY_VALUES_TR:
        key = int(value) if isinstance(value, (int, float, np.integer, np.floating)) else value
        return CATEGORY_VALUES_TR[feature].get(key, str(value))
    return f"{float(value):g}"


def load_pipeline(model_rel_path: str) -> Pipeline:
    """Veritabanındaki göreli model yolundan Pipeline yükler."""
    model_path = PROJECT_ROOT / model_rel_path
    if not model_path.exists():
        raise FileNotFoundError(f"Model dosyası bulunamadı: {model_path}")
    return joblib.load(model_path)


def load_best_pipeline(task_type: str) -> tuple[Pipeline, dict[str, Any]]:
    """Veritabanında en iyi olarak işaretli aktif modeli ve model_runs kaydını döndürür."""
    best_run = fetch_best_model_run(task_type)
    if best_run is None:
        raise RuntimeError(
            f"'{task_type}' için eğitilmiş model yok. Önce `python -m src.train_evaluate` çalıştırın."
        )
    return load_pipeline(best_run["model_path"]), best_run


def load_background_sample(task_type: str, n: int = BACKGROUND_SIZE) -> pd.DataFrame:
    """SHAP arka plan (referans) verisi olarak TRAIN kümesinden sabit tohumlu örneklem çeker."""
    _, _, all_features, _ = get_task_feature_spec(task_type)
    train_df = fetch_dataset_by_split(task_type, "train")
    return train_df[all_features].sample(n=min(n, len(train_df)), random_state=RANDOM_STATE)


def _build_explainer(
    clf: Any,
    background_transformed: np.ndarray | None,
) -> tuple[Callable[[np.ndarray], tuple[np.ndarray, float]], str]:
    """
    Model türüne uygun SHAP açıklayıcısını kurar.
    Dönüş: (X_transformed -> (pozitif sınıf SHAP matrisi, baz değer)) fonksiyonu ve çıktı birimi.
    """
    if isinstance(clf, (XGBClassifier, RandomForestClassifier)):
        explainer = shap.TreeExplainer(clf)
        unit = "log-odds" if isinstance(clf, XGBClassifier) else "olasılık"

        def run(X: np.ndarray) -> tuple[np.ndarray, float]:
            vals = explainer.shap_values(X)
            if isinstance(vals, list):
                vals = vals[1]
            vals = np.asarray(vals, dtype=float)
            if vals.ndim == 3:
                vals = vals[:, :, 1]
            ev = np.asarray(explainer.expected_value, dtype=float).ravel()
            return vals, float(ev[1] if len(ev) > 1 else ev[0])

        return run, unit

    if background_transformed is None:
        raise ValueError("Ağaç tabanlı olmayan modeller için SHAP arka plan verisi gereklidir.")

    if isinstance(clf, LogisticRegression):
        explainer = shap.LinearExplainer(clf, background_transformed)

        def run(X: np.ndarray) -> tuple[np.ndarray, float]:
            vals = np.asarray(explainer.shap_values(X), dtype=float)
            return vals, float(np.asarray(explainer.expected_value).ravel()[0])

        return run, "log-odds"

    # Kalibre edilmiş SVM vb. için model-bağımsız Permutation Explainer (olasılık birimi)
    masker = shap.maskers.Independent(background_transformed, max_samples=BACKGROUND_SIZE)
    explainer = shap.Explainer(lambda X: clf.predict_proba(X)[:, 1], masker, algorithm="permutation")

    def run(X: np.ndarray) -> tuple[np.ndarray, float]:
        exp = explainer(X)
        return np.asarray(exp.values, dtype=float), float(np.asarray(exp.base_values).ravel()[0])

    return run, "olasılık"


def explain_single_patient(
    pipeline: Pipeline,
    input_df: pd.DataFrame,
    task_type: str,
    background_df: pd.DataFrame | None = None,
    top_k: int = 8,
) -> dict[str, Any]:
    """
    Tek bir hasta için lokal SHAP değerlerini hesaplar. One-hot kolonların katkıları
    ait oldukları orijinal klinik öznitelikte toplanır ve hastanın gerçek değeriyle etiketlenir
    (örn. 'Kolesterol = Normalin Üstü').
    Dönüş değeri:
      - base_value: Modelin baz değeri (birimi 'unit' alanında)
      - unit: 'log-odds' veya 'olasılık'
      - top_features: En etkili top_k öznitelik listesi (DB predictions JSON için)
      - contributions_df: Tüm özniteliklerin katkı DataFrame'i (grafik için)
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["clf"]

    X_transformed = preprocessor.transform(input_df)
    bg_transformed = preprocessor.transform(background_df) if background_df is not None else None
    run, unit = _build_explainer(clf, bg_transformed)
    shap_matrix, base_val = run(X_transformed)

    raw_names = list(preprocessor.get_feature_names_out())
    per_column = pd.DataFrame(
        {
            "feature": [map_to_original_feature(n, task_type) for n in raw_names],
            "shap_value": shap_matrix[0],
        }
    )
    contrib_df = per_column.groupby("feature", as_index=False, sort=False)["shap_value"].sum()
    contrib_df["patient_value"] = [
        format_patient_value(f, input_df.iloc[0][f]) for f in contrib_df["feature"]
    ]
    contrib_df["label"] = [
        f"{FEATURE_NAMES_TR.get(f, f)} = {v}"
        for f, v in zip(contrib_df["feature"], contrib_df["patient_value"])
    ]
    contrib_df["abs_shap"] = contrib_df["shap_value"].abs()
    contrib_df = contrib_df.sort_values("abs_shap", ascending=False).reset_index(drop=True)

    top_features = [
        {
            "feature": row["feature"],
            "label": row["label"],
            "patient_value": row["patient_value"],
            "shap_value": round(float(row["shap_value"]), 4),
            "direction": "Risk Artırıcı" if row["shap_value"] >= 0 else "Risk Azaltıcı",
        }
        for _, row in contrib_df.head(top_k).iterrows()
    ]

    return {
        "base_value": round(base_val, 4),
        "unit": unit,
        "top_features": top_features,
        "contributions_df": contrib_df,
    }


def generate_global_shap_artifacts(task_type: str, sample_size: int = 1500) -> dict[str, Any]:
    """
    Veritabanındaki test kümesinden örneklem çekerek en iyi model için global SHAP beeswarm
    ve bar grafiklerini (Docs/figures/) ve JSON özetini (models/) üretir.
    """
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    pipeline, best_run = load_best_pipeline(task_type)
    model_name = best_run["model_name"]
    preprocessor = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["clf"]

    is_tree = isinstance(clf, (XGBClassifier, RandomForestClassifier))
    if not is_tree:
        sample_size = min(sample_size, 300)  # Permutation/Linear açıklayıcılar için makul süre

    X_test = load_task_splits(task_type).X_test
    X_sample = X_test.sample(n=min(sample_size, len(X_test)), random_state=RANDOM_STATE)
    X_transformed = preprocessor.transform(X_sample)
    bg = None if is_tree else preprocessor.transform(load_background_sample(task_type))
    run, unit = _build_explainer(clf, bg)
    shap_values, _ = run(X_transformed)

    raw_names = list(preprocessor.get_feature_names_out())
    display_names = [humanize_transformed_name(n, task_type) for n in raw_names]
    X_display_df = pd.DataFrame(X_transformed, columns=display_names)
    task_tr = "Kardiyovasküler Hastalık" if task_type == TASK_CARDIO else "Diyabet Riski"

    # 1. Global Beeswarm Summary Plot
    beeswarm_path = FIGURES_DIR / f"{task_type}_shap_beeswarm.png"
    plt.figure(figsize=(10, 6.5))
    shap.summary_plot(shap_values, X_display_df, show=False, max_display=12)
    plt.title(f"{task_tr} - Global SHAP Özeti ({model_name})", fontsize=12, pad=12)
    plt.tight_layout()
    plt.savefig(beeswarm_path, dpi=150, bbox_inches="tight")
    plt.close()

    # 2. Global Mean |SHAP| Bar Plot
    bar_path = FIGURES_DIR / f"{task_type}_shap_bar.png"
    imp_df = (
        pd.DataFrame(
            {
                "raw_feature": raw_names,
                "feature": display_names,
                "mean_abs_shap": np.abs(shap_values).mean(axis=0),
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    top10 = imp_df.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ax.barh(top10["feature"], top10["mean_abs_shap"], color="#1f77b4")
    ax.set_xlabel(f"Ortalama |SHAP Değeri| ({unit})")
    ax.set_title(f"{task_tr} - En Etkili 10 Öznitelik ({model_name})", fontsize=12)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    fig.savefig(bar_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary_payload = {
        "task_type": task_type,
        "model_name": model_name,
        "model_version": best_run["model_version"],
        "run_id": best_run["run_id"],
        "shap_unit": unit,
        "sample_size": int(len(X_sample)),
        "beeswarm_path": f"Docs/figures/{task_type}_shap_beeswarm.png",
        "bar_path": f"Docs/figures/{task_type}_shap_bar.png",
        "top_features": [
            {
                "rank": int(i + 1),
                "feature": row["feature"],
                "raw_feature": row["raw_feature"],
                "mean_abs_shap": round(float(row["mean_abs_shap"]), 4),
            }
            for i, row in imp_df.head(10).iterrows()
        ],
    }
    with open(MODELS_DIR / f"{task_type}_shap_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, ensure_ascii=False, indent=2)

    return summary_payload


def main() -> None:
    for task in VALID_TASKS:
        print(f"\n[SHAP] Global analiz üretiliyor: {task.upper()}...")
        summary = generate_global_shap_artifacts(task)
        print(f"  Model: {summary['model_name']} ({summary['model_version']}) | Birim: {summary['shap_unit']}")
        print(f"  Beeswarm: {summary['beeswarm_path']}")
        print(f"  Bar plot: {summary['bar_path']}")
        print("  İlk 5 Öznitelik:")
        for item in summary["top_features"][:5]:
            print(f"    {item['rank']}. {item['feature']} (Mean |SHAP| = {item['mean_abs_shap']:.4f})")

        # Lokal hasta testi (test kümesinin ilk hastası)
        pipe, _ = load_best_pipeline(task)
        sample_patient = load_task_splits(task).X_test.iloc[[0]]
        prob = float(pipe.predict_proba(sample_patient)[0, 1])
        local_exp = explain_single_patient(
            pipe, sample_patient, task, background_df=load_background_sample(task), top_k=3
        )
        print(f"  [Lokal Test] Örnek hasta risk olasılığı: {prob:.4f}")
        for feat in local_exp["top_features"]:
            print(f"    - {feat['label']}: {feat['shap_value']:+.4f} ({feat['direction']})")


if __name__ == "__main__":
    main()
