"""
Model Eğitimi, Hiperparametre Optimizasyonu ve Değerlendirme Betiği.
Her iki hastalık görevi (cardiovascular, diabetes) için 4 farklı algoritma
(Logistic Regression, Random Forest, XGBoost, SVM) aynı sabit SQL Train/Val/Test
bölünmesi üzerinde eğitilir, metrikler SQLite model_runs tablosuna kaydedilir ve
eğitilmiş pipeline'lar sürüm etiketiyle models/ klasörüne serileştirilir.

Yöntem özeti:
  * Hiperparametre araması: yalnızca TRAIN üzerinde 3-katlı StratifiedKFold + ROC-AUC.
  * Karar eşiği: VALIDATION kümesinde F1-skorunu en yükselten eşik seçilir; TEST kümesine
    aynı eşik bir kez uygulanır. Sınıf dengesizliği (diyabet %8.8 pozitif) sınıf ağırlığı
    ile değil eşik seçimiyle yönetilir; böylece modellerin olasılık çıktıları kalibre
    kalır ve arayüzde gösterilen "risk yüzdesi" gerçek risk oranını yansıtır.
  * Kalibrasyon kalitesi Brier skoru ile raporlanır.
  * Diyabet için ek ablasyon deneyi: HbA1c ve kan şekeri çıkarılarak aynı 4 model eğitilir.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from src.config import (
    DB_PATH,
    DIABETES_GLYCEMIC_FEATURES,
    FEATURE_SET_FULL,
    FEATURE_SET_NO_GLYCEMIC,
    MODELS_DIR,
    PROJECT_ROOT,
    RANDOM_STATE,
    TASK_DIABETES,
    VALID_TASKS,
)
from src.db_manager import get_connection, log_model_run
from src.preprocessing import build_preprocessor, load_task_splits

# Validation kümesinde taranacak karar eşikleri
THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """İkili sınıflandırma için verilen karar eşiğinde tüm akademik metrikleri hesaplar."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
    }


def select_threshold_on_validation(y_val: np.ndarray, val_prob: np.ndarray) -> float:
    """Validation kümesinde F1-skorunu en yükselten karar eşiğini döndürür (test kümesi kullanılmaz)."""
    scores = [
        f1_score(y_val, (val_prob >= t).astype(int), zero_division=0)
        for t in THRESHOLD_GRID
    ]
    return float(THRESHOLD_GRID[int(np.argmax(scores))])


def get_model_search_specs() -> list[dict[str, Any]]:
    """4 modelin estimator ve hiperparametre arama uzaylarını döndürür (her iki görev için ortak)."""
    return [
        {
            "key": "logistic_regression",
            "name": "Logistic Regression",
            "estimator": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            "search_type": "grid",
            "param_grid": {"clf__C": [0.01, 0.1, 1.0, 10.0]},
        },
        {
            "key": "random_forest",
            "name": "Random Forest",
            "estimator": RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            "search_type": "random",
            "n_iter": 6,
            "param_grid": {
                "clf__n_estimators": [150, 250],
                "clf__max_depth": [10, 16, None],
                "clf__min_samples_leaf": [2, 5, 10],
            },
        },
        {
            "key": "xgboost",
            "name": "XGBoost",
            "estimator": XGBClassifier(
                random_state=RANDOM_STATE,
                eval_metric="logloss",
                tree_method="hist",
                n_jobs=-1,
            ),
            "search_type": "random",
            "n_iter": 8,
            "param_grid": {
                "clf__n_estimators": [150, 250],
                "clf__max_depth": [4, 6, 8],
                "clf__learning_rate": [0.05, 0.1],
                "clf__subsample": [0.8, 1.0],
                "clf__colsample_bytree": [0.8, 1.0],
            },
        },
        {
            # Çekirdekli SVC, 48k-67k satırda O(n^2)-O(n^3) maliyet nedeniyle pratik değildir;
            # doğrusal SVM + sigmoid olasılık kalibrasyonu kullanılır.
            "key": "svm",
            "name": "SVM (LinearSVC + Calibrated)",
            "estimator": CalibratedClassifierCV(
                estimator=LinearSVC(random_state=RANDOM_STATE, max_iter=3000),
                cv=3,
                method="sigmoid",
            ),
            "search_type": "grid",
            "param_grid": {"clf__estimator__C": [0.1, 1.0, 5.0]},
        },
    ]


def archive_previous_model_runs(task_type: str, feature_set: str) -> None:
    """
    Önceki eğitimlerin model_runs kayıtlarını arşivler:
      * Tahmin (predictions) kaydına bağlı olanlar denetim izi için saklanır, is_active=0 / is_best=0 yapılır.
      * Hiçbir tahmine bağlı olmayanlar silinir ve artık hiçbir kaydın kullanmadığı model dosyaları diskten kaldırılır.
    """
    with get_connection(DB_PATH) as conn:
        conn.execute(
            "UPDATE model_runs SET is_active = 0, is_best = 0 WHERE task_type = ? AND feature_set = ?",
            (task_type, feature_set),
        )
        old_paths = {
            row["model_path"]
            for row in conn.execute(
                "SELECT DISTINCT model_path FROM model_runs WHERE task_type = ? AND feature_set = ?",
                (task_type, feature_set),
            )
        }
        conn.execute(
            """
            DELETE FROM model_runs
            WHERE task_type = ? AND feature_set = ?
              AND run_id NOT IN (SELECT DISTINCT run_id FROM predictions)
            """,
            (task_type, feature_set),
        )
        still_used = {row["model_path"] for row in conn.execute("SELECT DISTINCT model_path FROM model_runs")}

    for rel_path in old_paths - still_used:
        file_path = (PROJECT_ROOT / rel_path).resolve()
        if file_path.parent == MODELS_DIR.resolve() and file_path.exists():
            file_path.unlink()


def mark_best_model_in_db(run_ids: list[int]) -> None:
    """Bu eğitim oturumunda Validation ROC-AUC'si en yüksek modelin val/test kayıtlarını is_best=1 yapar."""
    with get_connection(DB_PATH) as conn:
        conn.executemany(
            "UPDATE model_runs SET is_best = 1 WHERE run_id = ?",
            [(rid,) for rid in run_ids],
        )


def train_and_evaluate_task(
    task_type: str,
    model_version: str,
    feature_set: str = FEATURE_SET_FULL,
) -> list[dict[str, Any]]:
    """Tek bir hastalık görevi (ve öznitelik kümesi) için 4 modeli eğitir, değerlendirir ve DB'ye yazar."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    archive_previous_model_runs(task_type, feature_set)

    exclude = DIABETES_GLYCEMIC_FEATURES if feature_set == FEATURE_SET_NO_GLYCEMIC else None
    file_suffix = "" if feature_set == FEATURE_SET_FULL else f"_{feature_set}"

    print(f"\n{'=' * 70}")
    print(f"[TRAIN] Görev: {task_type.upper()} | Öznitelik kümesi: {feature_set} | Sürüm: {model_version}")
    print(f"{'=' * 70}")

    splits = load_task_splits(task_type)
    print(
        f"  SQL'den çekilen boyutlar -> Train: {len(splits.X_train):,} | "
        f"Val: {len(splits.X_val):,} | Test: {len(splits.X_test):,}"
    )

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    results_summary: list[dict[str, Any]] = []
    eval_artifacts: dict[str, Any] = {}

    for spec in get_model_search_specs():
        model_key = spec["key"]
        model_name = spec["name"]
        print(f"\n  -> [{model_name}] Hiperparametre araması başlıyor...")

        t0 = time.perf_counter()
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(task_type, exclude_features=exclude)),
                ("clf", spec["estimator"]),
            ]
        )

        search_kwargs = dict(scoring="roc_auc", cv=cv, n_jobs=-1, refit=True)
        if spec["search_type"] == "grid":
            search = GridSearchCV(pipeline, param_grid=spec["param_grid"], **search_kwargs)
        else:
            search = RandomizedSearchCV(
                pipeline,
                param_distributions=spec["param_grid"],
                n_iter=spec["n_iter"],
                random_state=RANDOM_STATE,
                **search_kwargs,
            )

        # Hiperparametre araması yalnızca TRAIN seti üzerinde yapılır (sıfır veri sızıntısı)
        search.fit(splits.X_train, splits.y_train)
        elapsed = time.perf_counter() - t0

        best_pipe: Pipeline = search.best_estimator_
        clean_params = {
            k.replace("clf__", "").replace("estimator__", ""): v
            for k, v in search.best_params_.items()
        }

        # Karar eşiği yalnızca VALIDATION kümesinde seçilir
        val_prob = best_pipe.predict_proba(splits.X_val)[:, 1]
        threshold = select_threshold_on_validation(splits.y_val.values, val_prob)
        val_metrics = compute_classification_metrics(splits.y_val.values, val_prob, threshold)

        # Nihai Test değerlendirmesi (aynı eşikle, yalnızca bir kez)
        test_prob = best_pipe.predict_proba(splits.X_test)[:, 1]
        test_metrics = compute_classification_metrics(splits.y_test.values, test_prob, threshold)

        # Sürüm etiketli model serileştirme (eski tahminlerin modeli üzerine yazılmaz)
        file_name = f"{task_type}_{model_key}{file_suffix}_{model_version}.joblib"
        joblib.dump(best_pipe, MODELS_DIR / file_name)
        rel_model_path = f"models/{file_name}"

        common = dict(
            task_type=task_type,
            model_name=model_name,
            model_version=model_version,
            best_params=clean_params,
            decision_threshold=threshold,
            model_path=rel_model_path,
            training_seconds=elapsed,
            feature_set=feature_set,
        )
        val_run_id = log_model_run(split_evaluated="val", metrics=val_metrics, **common)
        test_run_id = log_model_run(split_evaluated="test", metrics=test_metrics, **common)

        # Arayüz ve rapor için ROC eğrisi + Confusion Matrix özetleri
        fpr, tpr, _ = roc_curve(splits.y_test.values, test_prob)
        if len(fpr) > 250:  # Grafikleri hafif tutmak için en fazla 250 nokta
            idx = np.linspace(0, len(fpr) - 1, 250).astype(int)
            fpr, tpr = fpr[idx], tpr[idx]
        eval_artifacts[model_name] = {
            "model_key": model_key,
            "roc_fpr": fpr.tolist(),
            "roc_tpr": tpr.tolist(),
            "test_roc_auc": test_metrics["roc_auc"],
            "decision_threshold": threshold,
            "confusion_matrix": confusion_matrix(
                splits.y_test.values, (test_prob >= threshold).astype(int)
            ).tolist(),
            "best_params": clean_params,
        }

        print(f"     Tamamlandı ({elapsed:.1f} sn) | En İyi Parametreler: {clean_params} | Eşik: {threshold:.2f}")
        for label, m in (("VAL ", val_metrics), ("TEST", test_metrics)):
            print(
                f"     {label} -> Acc: {m['accuracy']:.4f} | Prec: {m['precision']:.4f} | "
                f"Rec: {m['recall']:.4f} | F1: {m['f1']:.4f} | AUC: {m['roc_auc']:.4f} | Brier: {m['brier']:.4f}"
            )

        results_summary.append(
            {
                "model_name": model_name,
                "model_key": model_key,
                "val_roc_auc": val_metrics["roc_auc"],
                "val_metrics": val_metrics,
                "test_metrics": test_metrics,
                "run_ids": [val_run_id, test_run_id],
            }
        )

    # Validation ROC-AUC'ye göre en iyi modeli seç (test kümesi seçime katılmaz)
    best_entry = max(results_summary, key=lambda r: r["val_roc_auc"])
    if feature_set == FEATURE_SET_FULL:
        mark_best_model_in_db(best_entry["run_ids"])
        artifacts_path = MODELS_DIR / f"{task_type}_eval_artifacts.json"
        with open(artifacts_path, "w", encoding="utf-8") as f:
            json.dump(eval_artifacts, f, ensure_ascii=False, indent=2, default=str)

    print(
        f"\n  [EN İYİ MODEL - {task_type.upper()} / {feature_set}]: {best_entry['model_name']} "
        f"(Val ROC-AUC: {best_entry['val_roc_auc']:.4f} | "
        f"Test ROC-AUC: {best_entry['test_metrics']['roc_auc']:.4f})"
    )
    return results_summary


def main() -> None:
    t_total = time.perf_counter()
    model_version = datetime.now().strftime("v%Y%m%d_%H%M%S")
    for task in VALID_TASKS:
        train_and_evaluate_task(task, model_version, FEATURE_SET_FULL)

    # Ablasyon deneyi: diyabet etiketinin tanı kriterlerinden (HbA1c, glikoz) bağımsız öngörülebilirliği
    train_and_evaluate_task(TASK_DIABETES, model_version, FEATURE_SET_NO_GLYCEMIC)

    print(f"\n[TRAIN] Tüm modeller başarıyla eğitildi ({time.perf_counter() - t_total:.1f} sn).")


if __name__ == "__main__":
    main()
