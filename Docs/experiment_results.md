# Deneysel Sonuçlar ve Algoritma Karşılaştırması

Bu belgede Kardiyovasküler Hastalık ve Diyabet risk tahmini görevleri için 4 makine öğrenmesi algoritmasının (`Logistic Regression`, `Random Forest`, `XGBoost`, `SVM`) sonuçları karşılaştırılmaktadır. Tüm modeller birebir aynı SQLite veritabanı bölünmesi (`Train %70 / Validation %15 / Test %15`, `RANDOM_STATE = 42`) üzerinde eğitilip değerlendirilmiştir.

Tüm metrikler `data/saglik_risk.db` içindeki `model_runs` tablosunda saklanır (model sürümü: `v20261209_150908`). Ortam: Python 3.10, scikit-learn 1.7.2, xgboost 3.0.5, shap 0.49.1 (`requirements.txt`).

---

## 1. Deney Düzeneği ve Veri Sızıntısı Önlemleri
* Veri Kaynağı: Veriler doğrudan `data/saglik_risk.db` üzerinden SQL `INNER JOIN` sorgularıyla çekilmiştir; statik CSV erişimi yoktur.
* Ön İşleme (`src/preprocessing.py`): Sayısal kolonlara `SimpleImputer(median) + StandardScaler`, kategorik kolonlara `SimpleImputer(most_frequent) + OneHotEncoder` uygulanmıştır. Bu dönüşümler `Pipeline` içinde yalnızca `train` verisiyle `fit` edilmiştir.
* Hiperparametre Optimizasyonu: 3-katlı `StratifiedKFold` ve `ROC-AUC` metriğiyle yalnızca `train` kümesi üzerinde `GridSearchCV` / `RandomizedSearchCV` kullanılmıştır.
* Karar Eşiği Seçimi: Her model için karar eşiği, Validation kümesinde F1-skorunu en yükseltecek şekilde seçilmiştir (0.05–0.95 aralığı, 0.01 adım). Aynı eşik Test kümesine yalnızca bir kez uygulanmıştır. Seçilen eşik `model_runs.decision_threshold` kolonunda saklanır ve arayüzde sınıf kararında kullanılır.
* Sınıf Dengesizliği Stratejisi: Diyabet görevinde pozitif oran %8.8'dir. Bu dengesizlik sınıf ağırlıklandırması (`class_weight` / `scale_pos_weight`) yerine eşik seçimiyle yönetilmiştir. Sınıf ağırlığı modelin olasılık çıktısını sistematik olarak şişirir: ön denemede `scale_pos_weight=10` ile eğitilen diyabet XGBoost modelinin test kümesindeki ortalama tahmini %18.1 iken gerçek oran %8.8 idi. Bu durumda arayüzde gösterilen "risk yüzdesi" yanıltıcı olur. Ağırlıksız modeller kalibre olasılık üretir ve kalibrasyon kalitesi Brier skoru ile raporlanır (düşük = daha iyi).
* Model Seçimi: En iyi model, Validation ROC-AUC değerine göre seçilmiştir; test kümesi seçime katılmamıştır.
* SVM Ölçeklenebilirlik Kararı: 48.010 ve 67.302 satırlık eğitim kümelerinde çekirdekli (RBF) `SVC` modelinin maliyeti çok yüksektir ($O(n^2)$–$O(n^3)$). Bu nedenle `LinearSVC` kullanılmış ve olasılıkları `CalibratedClassifierCV(method='sigmoid', cv=3)` ile kalibre edilmiştir.

---

## 2. Kardiyovasküler Hastalık Tahmini Sonuçları
* Eğitim / Doğrulama / Test Boyutları: `48.010` / `10.288` / `10.288` (dengeli sınıf: `%49.47` pozitif)
* En İyi Model (Validation ROC-AUC'ye göre): XGBoost (Val `0.8032` → Test `0.8026`)

### Test Kümesi Karşılaştırması ($n = 10.288$)
| Model | Eşik | Accuracy | Precision | Recall | F1-Skoru | ROC-AUC | Brier | Süre (sn) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| XGBoost (En İyi) | 0.35 | 0.7100 | 0.6649 | 0.8340 | 0.7399 | 0.8026 | 0.1801 | 5.6 |
| Random Forest | 0.35 | 0.7069 | 0.6614 | 0.8352 | 0.7382 | 0.8006 | 0.1814 | 17.0 |
| SVM (LinearSVC + Calibrated) | 0.37 | 0.6965 | 0.6502 | 0.8367 | 0.7318 | 0.7925 | 0.1864 | 1.4 |
| Logistic Regression | 0.36 | 0.6897 | 0.6411 | 0.8472 | 0.7299 | 0.7927 | 0.1863 | 6.2 |

* XGBoost En İyi Hiperparametreler: `n_estimators=150, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=1.0`.
* Yorum: F1-optimal eşikler (~0.35) 0.5'in altındadır. Bu eşikler, Recall'u yaklaşık %83'e çıkarırken Accuracy'yi biraz düşürür. Bu tercih, hastalığı kaçırmamanın daha önemli olduğu erken teşhis/tarama senaryosuyla uyumludur. Ağaç tabanlı modeller doğrusal modellere göre küçük ama tutarlı bir ROC-AUC üstünlüğü göstermektedir (~0.01).

---

## 3. Diyabet Risk Tahmini Sonuçları
* Eğitim / Doğrulama / Test Boyutları: `67.302` / `14.422` / `14.422` (dengesiz sınıf: `%8.82` pozitif)
* En İyi Model (Validation ROC-AUC'ye göre): XGBoost (Val `0.9761` → Test `0.9799`)

### Test Kümesi Karşılaştırması ($n = 14.422$)
| Model | Eşik | Accuracy | Precision | Recall | F1-Skoru | ROC-AUC | Brier | Süre (sn) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| XGBoost (En İyi) | 0.40 | 0.9716 | 0.9407 | 0.7233 | 0.8178 | 0.9799 | 0.0223 | 5.2 |
| Random Forest | 0.34 | 0.9700 | 0.9242 | 0.7186 | 0.8085 | 0.9749 | 0.0228 | 14.5 |
| SVM (LinearSVC + Calibrated) | 0.43 | 0.9595 | 0.8289 | 0.6816 | 0.7481 | 0.9632 | 0.0312 | 1.4 |
| Logistic Regression | 0.45 | 0.9602 | 0.8518 | 0.6643 | 0.7465 | 0.9637 | 0.0312 | 1.3 |

* XGBoost En İyi Hiperparametreler: `n_estimators=250, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=1.0`.
* Yorum: Tüm modeller aynı eşik seçim kuralıyla ve kalibre olasılıklarla değerlendirildiğinde XGBoost tüm metriklerde öne çıkmaktadır. Modeller farklı olasılık ölçeklerinde (bir kısmı sınıf ağırlıklı, bir kısmı kalibre) ve sabit 0.5 eşiğiyle karşılaştırılsaydı, Precision/Recall farkları modelden değil eşik/kalibrasyon farkından kaynaklanacaktı; bu nedenle ortak eşik seçim kuralı kullanılmıştır.

---

## 4. Ablasyon Deneyi: HbA1c ve Kan Şekeri Olmadan Diyabet Tahmini

Gerekçe: Kullanılan diyabet veri setinde hedef etiket büyük ölçüde iki tanı kriterinden türetilmiştir. `HbA1c ≥ 7.0` veya `kan şekeri ≥ 220 mg/dL` olan 5.292 kaydın %100'ü diyabetiktir. Bu iki öznitelik ADA tanı kriterleriyle doğrudan ilişkilidir. Bu nedenle tam modelin ~0.98 ROC-AUC başarısı, büyük ölçüde tanı kuralının yeniden öğrenilmesini yansıtır; "erken risk öngörüsü" olarak yorumlanmamalıdır. Modelin bu iki değeri görmeden ne kadar risk öngörebildiğini ölçmek için aynı 4 model, aynı bölünme ve aynı yöntemle `hba1c_level` ve `blood_glucose_level` çıkarılarak yeniden eğitilmiştir (`model_runs.feature_set = 'no_glycemic'`).

### Test Kümesi ($n = 14.422$, öznitelikler: yaş, cinsiyet, BMI, hipertansiyon, kalp hastalığı, sigara geçmişi)
| Model | Eşik | Accuracy | Precision | Recall | F1-Skoru | ROC-AUC | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| XGBoost | 0.17 | 0.8372 | 0.2929 | 0.5983 | 0.3933 | 0.8409 | 0.0679 |
| Random Forest | 0.17 | 0.8444 | 0.2983 | 0.5653 | 0.3905 | 0.8380 | 0.0683 |
| Logistic Regression | 0.17 | 0.8470 | 0.3017 | 0.5590 | 0.3918 | 0.8356 | 0.0687 |
| SVM (LinearSVC + Calibrated) | 0.18 | 0.8658 | 0.3238 | 0.4788 | 0.3863 | 0.8344 | 0.0693 |

* Yorum: Glisemik ölçümler çıkarıldığında ROC-AUC `0.98` değerinden `~0.84` değerine, F1 ise `0.82` değerinden `~0.39` değerine düşmektedir. Demografik ve öykü bilgileri anlamlı bir risk sinyali taşır (AUC 0.84), ancak tam modelin yüksek başarısının asıl kaynağı tanı kriterleridir. Bu yüzden tam modelin başarısı bu sınırlılıkla birlikte değerlendirilmelidir.

---

## 5. Veri Setiyle İlgili Sınırlılıklar
* Kardiyovasküler: Veri setinde yaş aralığı `29.6–64.9` yıldır. Bu aralık dışındaki yaşlar için model ekstrapolasyon yapamaz ve en yakın sınır değerindeki gibi davranır; arayüz bu durumda uyarı verir. Tekrarlı kayıtlar silindikten sonra aynı özniteliklere sahip ancak farklı etiketli 34 kayıt kalmıştır (etiket gürültüsü).
* Diyabet: Veri setinde HbA1c `3.5–9.0`, kan şekeri ise `80–300 mg/dL` aralığındadır; bu aralık dışındaki girdiler için arayüz uyarı verir. Aynı özniteliklere sahip ancak farklı etiketli 182 kayıt bulunmaktadır. Veri seti 0.08 yaşından itibaren çocukları da içerir.
* Her iki veri seti de benchmark (Kaggle) kaynaklıdır. Yerel bir kohortta harici doğrulama yapılmamıştır.
