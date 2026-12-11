-- =============================================================================
-- Zeki Sistemlere Giriş - Örnek Rapor ve Karar Destek SQL Sorguları
-- Veritabanı: data/saglik_risk.db (SQLite / PostgreSQL uyumlu standart SQL)
-- =============================================================================

-- 1. Veri Kaynağı ve Cinsiyete Göre Hasta Demografi Özeti
SELECT
    data_source,
    sex,
    COUNT(*) AS hasta_sayisi,
    ROUND(AVG(age), 1) AS ortalama_yas,
    ROUND(MIN(age), 1) AS min_yas,
    ROUND(MAX(age), 1) AS max_yas
FROM patients
GROUP BY data_source, sex
ORDER BY data_source, hasta_sayisi DESC;

-- 2. Kardiyovasküler Veri Setinde Train / Val / Test Bölünme ve Sınıf Dengesi Kontrolü
SELECT
    dataset_split,
    COUNT(*) AS kayit_sayisi,
    SUM(CASE WHEN target_label = 1 THEN 1 ELSE 0 END) AS pozitif_vaka,
    ROUND(AVG(target_label) * 100.0, 2) AS pozitif_orani_yuzde,
    ROUND(AVG(ap_hi), 1) AS ort_sistolik,
    ROUND(AVG(bmi), 2) AS ort_bmi
FROM cardio_records
WHERE dataset_split IN ('train', 'val', 'test')
GROUP BY dataset_split
ORDER BY dataset_split;

-- 3. Diyabet Veri Setinde Train / Val / Test Bölünme ve HbA1c / Glikoz Özeti
SELECT
    dataset_split,
    COUNT(*) AS kayit_sayisi,
    SUM(CASE WHEN target_label = 1 THEN 1 ELSE 0 END) AS diyabet_pozitif,
    ROUND(AVG(target_label) * 100.0, 2) AS pozitif_orani_yuzde,
    ROUND(AVG(hba1c_level), 2) AS ort_hba1c,
    ROUND(AVG(blood_glucose_level), 1) AS ort_kan_sekeri
FROM diabetes_records
WHERE dataset_split IN ('train', 'val', 'test')
GROUP BY dataset_split
ORDER BY dataset_split;

-- 4. Aktif Eğitim Oturumunda Test Kümesi Performans Karşılaştırması (ROC-AUC Sıralı)
--    feature_set = 'no_glycemic' satırları diyabet ablasyon deneyidir (HbA1c ve kan şekeri hariç).
SELECT
    task_type,
    feature_set,
    model_name,
    model_version,
    ROUND(decision_threshold, 2) AS karar_esigi,
    ROUND(accuracy, 4) AS accuracy,
    ROUND(precision_score, 4) AS precision_score,
    ROUND(recall_score, 4) AS recall_score,
    ROUND(f1_score, 4) AS f1_score,
    ROUND(roc_auc, 4) AS roc_auc,
    ROUND(brier_score, 4) AS brier_score,
    ROUND(training_seconds, 1) AS egitim_suresi_sn,
    is_best,
    trained_at
FROM model_runs
WHERE split_evaluated = 'test' AND is_active = 1
ORDER BY task_type, feature_set, roc_auc DESC;

-- 5. Kardiyovasküler Riskin Kolesterol Düzeyine Göre Dağılımı (JOIN Örneği)
SELECT
    c.cholesterol AS kolesterol_duzeyi,
    COUNT(*) AS hasta_sayisi,
    ROUND(AVG(p.age), 1) AS ort_yas,
    ROUND(AVG(c.ap_hi), 1) AS ort_sistolik,
    ROUND(AVG(c.target_label) * 100.0, 2) AS kardiyo_risk_orani_yuzde
FROM cardio_records c
INNER JOIN patients p ON c.patient_id = p.patient_id
WHERE c.target_label IS NOT NULL
GROUP BY c.cholesterol
ORDER BY c.cholesterol;

-- 6. Diyabet Riskinin Sigara Geçmişi ve Hipertansiyon Durumuna Göre Dağılımı
SELECT
    d.smoking_history AS sigara_gecmisi,
    d.hypertension AS hipertansiyon,
    COUNT(*) AS hasta_sayisi,
    ROUND(AVG(d.hba1c_level), 2) AS ort_hba1c,
    ROUND(AVG(d.target_label) * 100.0, 2) AS diyabet_orani_yuzde
FROM diabetes_records d
WHERE d.target_label IS NOT NULL
GROUP BY d.smoking_history, d.hypertension
ORDER BY diyabet_orani_yuzde DESC;

-- 7. Arayüzden Girilen Canlı Tahminlerin Detaylı Denetim Günlüğü (3 Tablolu JOIN)
SELECT
    pr.prediction_id,
    pr.task_type,
    p.age,
    p.sex,
    m.model_name,
    m.model_version,
    pr.predicted_class,
    ROUND(pr.risk_probability * 100.0, 2) AS risk_yuzdesi,
    pr.risk_level,
    pr.predicted_at
FROM predictions pr
INNER JOIN patients p ON pr.patient_id = p.patient_id
INNER JOIN model_runs m ON pr.run_id = m.run_id
ORDER BY pr.prediction_id DESC
LIMIT 50;

-- 8. Görev ve Risk Seviyesine Göre Canlı Tahmin Dağılımı
SELECT
    task_type,
    risk_level,
    COUNT(*) AS tahmin_sayisi,
    ROUND(AVG(risk_probability) * 100.0, 2) AS ort_risk_yuzdesi
FROM predictions
GROUP BY task_type, risk_level
ORDER BY task_type, tahmin_sayisi DESC;
