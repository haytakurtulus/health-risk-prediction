"""
Kardiyovasküler Hastalık ve Diyabet Risk Tahmin Sistemi - Streamlit Karar Destek Arayüzü.
Tüm veriler, model metrikleri ve canlı hasta tahminleri ilişkisel SQLite veritabanı
(data/saglik_risk.db) üzerinden yönetilir.
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    DB_PATH,
    DOCS_DIR,
    MODELS_DIR,
    RISK_THRESHOLDS,
    TASK_CARDIO,
    TASK_DIABETES,
    classify_risk_level,
)
from src.db_manager import (
    fetch_best_model_run,
    fetch_training_ranges,
    get_connection,
    get_readonly_connection,
    get_table_summary,
    insert_live_cardio_patient_and_prediction,
    insert_live_diabetes_patient_and_prediction,
)
from src.explainability import (
    FEATURE_NAMES_TR,
    explain_single_patient,
    load_background_sample,
    load_pipeline,
)

st.set_page_config(
    page_title="Kardiyovasküler & Diyabet Risk Karar Destek Sistemi",
    layout="wide",
)

TASK_LABELS = {TASK_CARDIO: "Kardiyovasküler Hastalık", TASK_DIABETES: "Diyabet Riski"}


@st.cache_resource
def load_model_pipeline(model_rel_path: str):
    """Serileştirilmiş Pipeline dosyasını önbellekli yükler (yol sürüm etiketi içerdiği için yeniden eğitimde önbellek tazelenir)."""
    return load_pipeline(model_rel_path)


@st.cache_data
def cached_background_sample(task_type: str) -> pd.DataFrame:
    """SHAP arka plan örneklemini (TRAIN kümesinden) önbellekli çeker."""
    return load_background_sample(task_type)


@st.cache_data
def cached_training_ranges(task_type: str) -> dict[str, tuple[float, float]]:
    """Eğitim kümesindeki sayısal öznitelik aralıklarını önbellekli çeker."""
    return fetch_training_ranges(task_type)


def fetch_model_runs_df(task_type: str, split: str, feature_set: str = "full") -> pd.DataFrame:
    """Aktif eğitim oturumuna ait model_runs kayıtlarını SQL ile çeker."""
    query = """
        SELECT
            run_id,
            model_name AS "Model",
            ROUND(decision_threshold, 2) AS "Karar Eşiği",
            ROUND(accuracy, 4) AS "Accuracy",
            ROUND(precision_score, 4) AS "Precision",
            ROUND(recall_score, 4) AS "Recall",
            ROUND(f1_score, 4) AS "F1-Skoru",
            ROUND(roc_auc, 4) AS "ROC-AUC",
            ROUND(brier_score, 4) AS "Brier",
            ROUND(training_seconds, 1) AS "Süre (sn)",
            CASE WHEN is_best = 1 THEN 'Evet' ELSE 'Hayır' END AS "En İyi",
            model_version AS "Sürüm"
        FROM model_runs
        WHERE task_type = ? AND split_evaluated = ? AND feature_set = ? AND is_active = 1
        ORDER BY roc_auc DESC
    """
    with get_connection(DB_PATH) as conn:
        return pd.read_sql_query(query, conn, params=(task_type, split, feature_set))


def render_risk_gauge(probability: float, risk_level: str, threshold: float) -> go.Figure:
    """Risk olasılığı için Plotly gösterge (gauge) grafiği oluşturur; çizgi modelin karar eşiğidir."""
    low, mod = RISK_THRESHOLDS["low"] * 100, RISK_THRESHOLDS["moderate"] * 100
    bar_color = "#2ecc71" if risk_level == "Düşük" else ("#f39c12" if risk_level == "Orta" else "#e74c3c")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability * 100.0,
            number={"suffix": "%", "valueformat": ".1f"},
            title={"text": f"Tahmini Risk Olasılığı ({risk_level} Risk)"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": bar_color},
                "steps": [
                    {"range": [0, low], "color": "rgba(46, 204, 113, 0.2)"},
                    {"range": [low, mod], "color": "rgba(243, 156, 18, 0.2)"},
                    {"range": [mod, 100], "color": "rgba(231, 76, 60, 0.2)"},
                ],
                "threshold": {
                    "line": {"color": "#2c3e50", "width": 3},
                    "thickness": 0.75,
                    "value": threshold * 100.0,
                },
            },
        )
    )
    fig.update_layout(height=280, margin=dict(l=20, r=20, t=50, b=10))
    return fig


def render_local_shap_chart(contrib_df: pd.DataFrame, unit: str, top_k: int = 8) -> go.Figure:
    """Tekil hasta için en etkili lokal SHAP katkılarını yatay bar grafiğiyle çizer."""
    top = contrib_df.head(top_k).iloc[::-1].copy()
    top["Yön"] = top["shap_value"].apply(lambda v: "Risk Artırıcı (+)" if v >= 0 else "Risk Azaltıcı (-)")
    fig = px.bar(
        top,
        x="shap_value",
        y="label",
        orientation="h",
        color="Yön",
        color_discrete_map={"Risk Artırıcı (+)": "#e74c3c", "Risk Azaltıcı (-)": "#3498db"},
        labels={"shap_value": f"SHAP Katkı Değeri ({unit})", "label": "Klinik Öznitelik = Hasta Değeri"},
        title="Bu Hasta İçin Kararı En Çok Etkileyen Klinik Faktörler (Lokal SHAP)",
    )
    fig.update_layout(height=360, margin=dict(l=10, r=20, t=45, b=20), legend_title_text="")
    return fig


def warn_out_of_range(task_type: str, values: dict[str, float]) -> None:
    """Eğitim verisi aralığı dışındaki girdiler için kullanıcıyı uyarır (model bu bölgede ekstrapolasyon yapar)."""
    ranges = cached_training_ranges(task_type)
    messages = []
    for feature, value in values.items():
        if feature in ranges:
            lo, hi = ranges[feature]
            if not (lo <= value <= hi):
                messages.append(
                    f"**{FEATURE_NAMES_TR.get(feature, feature)}** = {value:g} "
                    f"(eğitim verisindeki aralık: {lo:g} – {hi:g})"
                )
    if messages:
        st.warning(
            "Aşağıdaki değerler modelin eğitildiği veri aralığının dışındadır. Model bu bölgede "
            "en yakın sınır değerine göre davranır; sonuç güvenilir olmayabilir:\n\n- " + "\n- ".join(messages)
        )


def run_prediction_and_show(
    task_type: str,
    best_run: dict[str, Any],
    input_df: pd.DataFrame,
    insert_fn,
    patient_data: dict[str, Any],
    record_data: dict[str, Any],
    extra_info: str = "",
) -> None:
    """Tahmin, lokal SHAP, veritabanı kaydı ve görselleştirme adımlarını ortak yürütür."""
    pipe = load_model_pipeline(best_run["model_path"])
    threshold = float(best_run["decision_threshold"])
    prob = float(pipe.predict_proba(input_df)[0, 1])
    pred_class = int(prob >= threshold)
    risk_level = classify_risk_level(prob)
    local_shap = explain_single_patient(
        pipe, input_df, task_type, background_df=cached_background_sample(task_type), top_k=8
    )

    try:
        patient_id, record_id, prediction_id = insert_fn(
            patient_data=patient_data,
            record_data=record_data,
            run_id=best_run["run_id"],
            predicted_class=pred_class,
            risk_probability=prob,
            risk_level=risk_level,
            shap_top_features=local_shap["top_features"],
        )
    except Exception as exc:
        st.error(f"Kayıt veritabanına işlenirken doğrulama hatası oluştu: {exc}")
        return

    st.success(
        f"Kayıt veritabanına işlendi (`patient_id={patient_id}`, `record_id={record_id}`, "
        f"`prediction_id={prediction_id}`{extra_info}) - Model sınıf kararı: "
        f"**{'Pozitif' if pred_class else 'Negatif'}** (karar eşiği `{threshold:.2f}`)"
    )
    r1, r2 = st.columns([1, 1.4])
    with r1:
        st.plotly_chart(render_risk_gauge(prob, risk_level, threshold), width="stretch")
    with r2:
        st.plotly_chart(render_local_shap_chart(local_shap["contributions_df"], local_shap["unit"]), width="stretch")


def render_tab_live_prediction() -> None:
    """Sekme 1: Yeni hasta klinik girişi, anlık tahmin, lokal SHAP ve veritabanına kayıt."""
    st.subheader("Yeni Hasta Klinik Değerlendirme ve Risk Tahmini")

    col_sel1, col_sel2 = st.columns([2, 1])
    with col_sel1:
        task_type = st.radio(
            "Değerlendirilecek Hastalık Modülü",
            options=[TASK_CARDIO, TASK_DIABETES],
            format_func=TASK_LABELS.get,
            horizontal=True,
        )
    with col_sel2:
        data_source = st.selectbox(
            "Veri Kaynağı Etiketi",
            options=["live_ui", "local_tr_clinic"],
            help="Canlı arayüz veya yerel klinik kaynak ayrımı için veritabanında saklanır.",
        )

    best_run = fetch_best_model_run(task_type)
    if best_run is None:
        st.error(
            f"'{TASK_LABELS[task_type]}' için eğitilmiş model bulunamadı. "
            "Önce `python -m src.train_evaluate` komutunu çalıştırın."
        )
        return
    st.caption(
        f"Aktif Karar Destek Modeli: **{best_run['model_name']}** (`{best_run['model_version']}`) - "
        f"Test ROC-AUC: `{best_run['roc_auc']:.4f}` | Karar eşiği: `{best_run['decision_threshold']:.2f}` | "
        f"`run_id = {best_run['run_id']}`"
    )

    if task_type == TASK_CARDIO:
        with st.form("cardio_form", enter_to_submit=False):
            c1, c2, c3 = st.columns(3)
            with c1:
                age = st.number_input("Yaş (yıl)", min_value=18.0, max_value=100.0, value=54.0, step=1.0)
                sex = st.selectbox("Cinsiyet", options=["Female", "Male"], format_func=lambda x: "Kadın" if x == "Female" else "Erkek")
                height_cm = st.number_input("Boy (cm)", min_value=120.0, max_value=220.0, value=170.0, step=1.0)
                weight_kg = st.number_input("Kilo (kg)", min_value=30.0, max_value=200.0, value=78.0, step=0.5)
            with c2:
                ap_hi = st.number_input("Sistolik Tansiyon (Büyük, mmHg)", min_value=60, max_value=250, value=135, step=1)
                ap_lo = st.number_input("Diyastolik Tansiyon (Küçük, mmHg)", min_value=40, max_value=180, value=85, step=1)
                cholesterol = st.selectbox(
                    "Kolesterol Düzeyi",
                    options=[1, 2, 3],
                    format_func=lambda x: {1: "1 - Normal", 2: "2 - Normalin Üstü", 3: "3 - Yüksek"}[x],
                )
                glucose_cat = st.selectbox(
                    "Glikoz Düzeyi",
                    options=[1, 2, 3],
                    format_func=lambda x: {1: "1 - Normal", 2: "2 - Normalin Üstü", 3: "3 - Yüksek"}[x],
                )
            with c3:
                smoke = st.selectbox("Sigara Kullanımı", options=[0, 1], format_func=lambda x: "Hayır" if x == 0 else "Evet")
                alco = st.selectbox("Alkol Kullanımı", options=[0, 1], format_func=lambda x: "Hayır" if x == 0 else "Evet")
                active = st.selectbox("Düzenli Fiziksel Aktivite", options=[1, 0], format_func=lambda x: "Evet" if x == 1 else "Hayır")

            submitted = st.form_submit_button("Risk Analizini Başlat ve Veritabanına Kaydet", type="primary")

        if submitted:
            if ap_hi <= ap_lo:
                st.error("Sistolik tansiyon (büyük), diyastolik tansiyondan (küçük) yüksek olmalıdır.")
                return

            bmi = round(weight_kg / ((height_cm / 100.0) ** 2), 2)
            if not (12.0 <= bmi <= 70.0):
                st.error(
                    f"Girilen boy ({height_cm:.0f} cm) ve kilo ({weight_kg:.1f} kg) değerleriyle "
                    f"hesaplanan Vücut Kitle İndeksi (BMI = {bmi:.2f}) klinik geçerlilik aralığının "
                    f"(12 – 70) dışındadır. Lütfen boy ve kilo değerlerini kontrol edin."
                )
                return

            pulse_pressure = int(ap_hi - ap_lo)
            record_data = {
                "height_cm": height_cm,
                "weight_kg": weight_kg,
                "bmi": bmi,
                "ap_hi": int(ap_hi),
                "ap_lo": int(ap_lo),
                "pulse_pressure": pulse_pressure,
                "cholesterol": int(cholesterol),
                "glucose_cat": int(glucose_cat),
                "smoke": int(smoke),
                "alco": int(alco),
                "active": int(active),
            }
            input_df = pd.DataFrame([{"age": age, "sex": sex, **record_data}])
            warn_out_of_range(task_type, {"age": age, "height_cm": height_cm, "weight_kg": weight_kg,
                                          "bmi": bmi, "ap_hi": ap_hi, "ap_lo": ap_lo})
            run_prediction_and_show(
                task_type, best_run, input_df, insert_live_cardio_patient_and_prediction,
                patient_data={"age": age, "sex": sex, "data_source": data_source},
                record_data=record_data,
                extra_info=f" | BMI: `{bmi}`, Nabız Basıncı: `{pulse_pressure}` mmHg",
            )

    else:
        st.info(
            "Not: Bu veri setinde diyabet etiketi büyük ölçüde HbA1c ve kan şekeri değerlerinden "
            "türetilmiştir (tanı kriterleri). Bu nedenle model, bu iki değere güçlü biçimde dayanır. "
            "Ayrıntı için 'Model Karşılaştırma' sekmesindeki ablasyon deneyine bakınız.",
                    )
        with st.form("diabetes_form", enter_to_submit=False):
            c1, c2 = st.columns(2)
            with c1:
                age = st.number_input("Yaş (yıl)", min_value=1.0, max_value=100.0, value=52.0, step=1.0)
                sex = st.selectbox(
                    "Cinsiyet",
                    options=["Female", "Male", "Other"],
                    format_func=lambda x: {"Female": "Kadın", "Male": "Erkek", "Other": "Diğer"}[x],
                )
                bmi = st.number_input("Vücut Kitle İndeksi (BMI)", min_value=10.0, max_value=100.0, value=28.5, step=0.1)
                smoking_history = st.selectbox(
                    "Sigara Geçmişi",
                    options=["never", "former", "current", "not current", "ever", "No Info"],
                    format_func=lambda x: {
                        "never": "Hiç İçmedi",
                        "former": "Bıraktı",
                        "current": "Aktif İçici",
                        "not current": "Şu An İçmiyor",
                        "ever": "Geçmişte İçti",
                        "No Info": "Bilgi Yok",
                    }[x],
                )
            with c2:
                hba1c_level = st.number_input("HbA1c Seviyesi (%)", min_value=3.0, max_value=15.0, value=6.1, step=0.1)
                blood_glucose_level = st.number_input("Kan Şekeri (mg/dL)", min_value=40.0, max_value=600.0, value=145.0, step=1.0)
                hypertension = st.selectbox("Hipertansiyon Öyküsü", options=[0, 1], format_func=lambda x: "Yok" if x == 0 else "Var")
                heart_disease = st.selectbox("Kalp Hastalığı Öyküsü", options=[0, 1], format_func=lambda x: "Yok" if x == 0 else "Var")

            submitted = st.form_submit_button("Risk Analizini Başlat ve Veritabanına Kaydet", type="primary")

        if submitted:
            record_data = {
                "hypertension": int(hypertension),
                "heart_disease": int(heart_disease),
                "smoking_history": smoking_history,
                "bmi": bmi,
                "hba1c_level": hba1c_level,
                "blood_glucose_level": blood_glucose_level,
            }
            input_df = pd.DataFrame([{"age": age, "sex": sex, **record_data}])
            warn_out_of_range(task_type, {"age": age, "bmi": bmi, "hba1c_level": hba1c_level,
                                          "blood_glucose_level": blood_glucose_level})
            run_prediction_and_show(
                task_type, best_run, input_df, insert_live_diabetes_patient_and_prediction,
                patient_data={"age": age, "sex": sex, "data_source": data_source},
                record_data=record_data,
            )


def render_tab_model_comparison() -> None:
    """Sekme 2: SQL model_runs karşılaştırması, ROC eğrileri, Confusion Matrix, ablasyon ve Global SHAP."""
    st.subheader("Algoritma Karşılaştırması ve Global SHAP Açıklanabilirliği")

    f1, f2 = st.columns(2)
    with f1:
        task_type = st.selectbox("Hastalık Görevi", options=[TASK_CARDIO, TASK_DIABETES], format_func=TASK_LABELS.get)
    with f2:
        split = st.selectbox(
            "Değerlendirme Kümesi",
            options=["test", "val"],
            format_func=lambda x: "Test (%15)" if x == "test" else "Validation (%15)",
        )
    task_label = TASK_LABELS[task_type]

    runs_df = fetch_model_runs_df(task_type, split)
    if runs_df.empty:
        st.info("Bu görev için aktif model kaydı yok. Önce `python -m src.train_evaluate` çalıştırın.")
        return

    st.markdown("#### Veritabanı (`model_runs`) Metrik Tablosu")
    st.caption(
        "Karar eşiği her model için Validation kümesinde F1-skorunu en yükseltecek şekilde seçilmiş ve "
        "Test kümesine aynen uygulanmıştır. Brier skoru olasılık kalibrasyonunu ölçer (düşük = daha iyi)."
    )
    st.dataframe(runs_df, width="stretch", hide_index=True)

    melted = runs_df.melt(
        id_vars=["Model"],
        value_vars=["Accuracy", "Precision", "Recall", "F1-Skoru", "ROC-AUC"],
        var_name="Metrik",
        value_name="Skor",
    )
    bar_fig = px.bar(
        melted, x="Metrik", y="Skor", color="Model", barmode="group", range_y=[0, 1.05],
        title=f"{task_label} - Algoritma Performans Kıyaslaması ({split.upper()})",
    )
    st.plotly_chart(bar_fig, width="stretch")

    # ROC Eğrileri ve Confusion Matrix
    artifacts_path = MODELS_DIR / f"{task_type}_eval_artifacts.json"
    if artifacts_path.exists():
        with open(artifacts_path, encoding="utf-8") as f:
            artifacts = json.load(f)

        c_roc, c_cm = st.columns([1.3, 1])
        with c_roc:
            roc_fig = go.Figure()
            for model_name, data in artifacts.items():
                roc_fig.add_trace(go.Scatter(
                    x=data["roc_fpr"], y=data["roc_tpr"], mode="lines",
                    name=f"{model_name} (AUC={data['test_roc_auc']:.4f})",
                ))
            roc_fig.add_trace(go.Scatter(
                x=[0, 1], y=[0, 1], mode="lines", name="Rastgele (AUC=0.50)",
                line=dict(dash="dash", color="gray"),
            ))
            roc_fig.update_layout(
                title="Test Kümesi ROC Eğrileri",
                xaxis_title="Yanlış Pozitif Oranı (FPR)",
                yaxis_title="Doğru Pozitif Oranı (TPR)",
                height=400,
            )
            st.plotly_chart(roc_fig, width="stretch")

        with c_cm:
            selected_cm_model = st.selectbox("Confusion Matrix Modeli", options=list(artifacts.keys()))
            cm = artifacts[selected_cm_model]["confusion_matrix"]
            cm_fig = px.imshow(
                cm,
                text_auto=True,
                x=["Tahmin: Negatif (0)", "Tahmin: Pozitif (1)"],
                y=["Gerçek: Negatif (0)", "Gerçek: Pozitif (1)"],
                color_continuous_scale="Blues",
                title=f"Confusion Matrix - {selected_cm_model} (eşik {artifacts[selected_cm_model]['decision_threshold']:.2f})",
            )
            cm_fig.update_layout(height=340)
            st.plotly_chart(cm_fig, width="stretch")

    # Diyabet ablasyon deneyi
    if task_type == TASK_DIABETES:
        ablation_df = fetch_model_runs_df(task_type, split, feature_set="no_glycemic")
        if not ablation_df.empty:
            st.markdown("#### Ablasyon Deneyi: HbA1c ve Kan Şekeri Olmadan")
            st.caption(
                "Veri setindeki diyabet etiketi büyük ölçüde HbA1c ve kan şekeri (tanı kriterleri) ile "
                "belirlendiği için, aynı 4 model bu iki öznitelik çıkarılarak yeniden eğitilmiştir. "
                "Bu tablo, modelin yalnızca demografik ve öykü bilgileriyle ne kadar risk öngörebildiğini gösterir."
            )
            st.dataframe(ablation_df.drop(columns=["En İyi"]), width="stretch", hide_index=True)

    # Global SHAP Görselleri
    best_run = fetch_best_model_run(task_type)
    best_name = best_run["model_name"] if best_run else "-"
    st.markdown(f"#### Global SHAP Açıklanabilirlik Analizi (En İyi Model: {best_name})")
    beeswarm_img = DOCS_DIR / "figures" / f"{task_type}_shap_beeswarm.png"
    bar_img = DOCS_DIR / "figures" / f"{task_type}_shap_bar.png"
    s1, s2 = st.columns(2)
    with s1:
        if beeswarm_img.exists():
            st.image(str(beeswarm_img), caption="Global SHAP Beeswarm Özeti", width="stretch")
    with s2:
        if bar_img.exists():
            st.image(str(bar_img), caption="Ortalama |SHAP| Öznitelik Önemi", width="stretch")


def render_tab_database_and_sql() -> None:
    """Sekme 3: Veritabanı özet istatistikleri, canlı tahmin kayıtları ve hazır SQL sorguları."""
    st.subheader("İlişkisel Veritabanı Kayıtları ve SQL Raporlama")

    summary = get_table_summary(DB_PATH)
    cols = st.columns(5)
    labels = [
        ("Toplam Hasta", "patients"),
        ("Kardiyo Kayıt", "cardio_records"),
        ("Diyabet Kayıt", "diabetes_records"),
        ("Model Koşumu", "model_runs"),
        ("Canlı Tahmin", "predictions"),
    ]
    for col, (lbl, key) in zip(cols, labels):
        col.metric(lbl, f"{summary[key]:,}")

    st.markdown("#### Son Canlı Tahmin Kayıtları (`predictions` JOIN `patients` JOIN `model_runs`)")
    with get_connection(DB_PATH) as conn:
        pred_df = pd.read_sql_query(
            """
            SELECT
                pr.prediction_id AS "Tahmin ID",
                pr.task_type AS "Görev",
                p.age AS "Yaş",
                p.sex AS "Cinsiyet",
                p.data_source AS "Kaynak",
                m.model_name AS "Model",
                m.model_version AS "Model Sürümü",
                ROUND(pr.risk_probability * 100.0, 2) AS "Risk (%)",
                pr.risk_level AS "Risk Seviyesi",
                pr.predicted_at AS "Zaman"
            FROM predictions pr
            INNER JOIN patients p ON pr.patient_id = p.patient_id
            INNER JOIN model_runs m ON pr.run_id = m.run_id
            ORDER BY pr.prediction_id DESC
            LIMIT 100
            """,
            conn,
        )

    if pred_df.empty:
        st.info("Henüz Sekme 1 üzerinden canlı hasta tahmini yapılmadı. İlk tahmini yaptığınızda burada görünecektir.")
    else:
        st.dataframe(pred_df, width="stretch", hide_index=True)

    st.markdown("#### Hazır Rapor SQL Sorguları (`Docs/sample_queries.sql`)")
    predefined_queries = {
        "1. Veri Kaynağı ve Cinsiyete Göre Demografi Özeti": """
            SELECT data_source, sex, COUNT(*) AS hasta_sayisi, ROUND(AVG(age), 1) AS ortalama_yas
            FROM patients GROUP BY data_source, sex ORDER BY data_source, hasta_sayisi DESC;
        """,
        "2. Kardiyovasküler Train/Val/Test Sınıf Dengesi": """
            SELECT dataset_split, COUNT(*) AS kayit_sayisi,
                   ROUND(AVG(target_label) * 100.0, 2) AS pozitif_yuzde,
                   ROUND(AVG(ap_hi), 1) AS ort_sistolik, ROUND(AVG(bmi), 2) AS ort_bmi
            FROM cardio_records WHERE dataset_split IN ('train', 'val', 'test')
            GROUP BY dataset_split ORDER BY dataset_split;
        """,
        "3. Diyabet Train/Val/Test ve HbA1c Özeti": """
            SELECT dataset_split, COUNT(*) AS kayit_sayisi,
                   ROUND(AVG(target_label) * 100.0, 2) AS pozitif_yuzde,
                   ROUND(AVG(hba1c_level), 2) AS ort_hba1c,
                   ROUND(AVG(blood_glucose_level), 1) AS ort_kan_sekeri
            FROM diabetes_records WHERE dataset_split IN ('train', 'val', 'test')
            GROUP BY dataset_split ORDER BY dataset_split;
        """,
        "4. Aktif Modeller - Test Kümesi (ROC-AUC Sıralı)": """
            SELECT task_type, feature_set, model_name, ROUND(decision_threshold, 2) AS esik,
                   ROUND(accuracy, 4) AS accuracy, ROUND(f1_score, 4) AS f1_score,
                   ROUND(roc_auc, 4) AS roc_auc, ROUND(brier_score, 4) AS brier, is_best
            FROM model_runs WHERE split_evaluated = 'test' AND is_active = 1
            ORDER BY task_type, feature_set, roc_auc DESC;
        """,
        "5. Kolesterol Düzeyine Göre Kardiyovasküler Risk (JOIN)": """
            SELECT c.cholesterol AS kolesterol, COUNT(*) AS hasta_sayisi,
                   ROUND(AVG(p.age), 1) AS ort_yas,
                   ROUND(AVG(c.target_label) * 100.0, 2) AS risk_yuzdesi
            FROM cardio_records c INNER JOIN patients p ON c.patient_id = p.patient_id
            WHERE c.target_label IS NOT NULL GROUP BY c.cholesterol ORDER BY c.cholesterol;
        """,
    }

    selected_q_name = st.selectbox("Hazır Sorgu Seçin", options=list(predefined_queries.keys()))
    sql_text = st.text_area(
        "SQL Sorgusu (salt-okunur bağlantı; yalnızca SELECT / WITH sorguları)",
        value=predefined_queries[selected_q_name].strip(),
        height=120,
    )

    if st.button("SQL Sorgusunu Çalıştır"):
        first_word = sql_text.strip().lstrip("(").split(None, 1)[0].upper() if sql_text.strip() else ""
        if first_word not in ("SELECT", "WITH"):
            st.error("Yalnızca SELECT veya WITH ile başlayan okuma sorguları çalıştırılabilir.")
        else:
            try:
                # Salt-okunur bağlantı: veri değiştiren hiçbir ifade çalışamaz
                with get_readonly_connection(DB_PATH) as conn:
                    res_df = pd.read_sql_query(sql_text, conn)
                st.dataframe(res_df, width="stretch", hide_index=True)
            except Exception as exc:
                st.error(f"SQL Hatası: {exc}")


def main() -> None:
    st.title("Kardiyovasküler Hastalık ve Diyabet Risk Tahmin Sistemi")
    st.warning(
        "**Klinik Uyarı:** Bu uygulama *Zeki Sistemlere Giriş* dersi kapsamında geliştirilmiş bir "
        "**erken teşhis karar destek sistemidir**. Üretilen risk skorları ve SHAP açıklamaları "
        "tıbbi tanı veya tedavi yerine geçmez."
    )

    tab1, tab2, tab3 = st.tabs(
        ["Yeni Hasta Risk Analizi", "Model Karşılaştırma & Global SHAP", "Veritabanı & SQL Sorgulama"]
    )
    with tab1:
        render_tab_live_prediction()
    with tab2:
        render_tab_model_comparison()
    with tab3:
        render_tab_database_and_sql()


if __name__ == "__main__":
    main()
