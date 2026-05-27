"""
Full training pipeline — runs outside Jupyter for speed.
Produces:
  models/model.pkl
  models/metrics.json
  models/feature_importance.csv
  plots/  (all EDA + model charts)
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import json, time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.dummy import DummyClassifier
import lightgbm as lgb
import joblib

from src.features import (
    load_sessions, load_hits_target_flags, build_features,
    get_feature_columns, TARGET_EVENTS
)

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.dpi"] = 120

BASE = Path(__file__).parent
PLOTS = BASE / "plots"
PLOTS.mkdir(exist_ok=True)
MODEL_DIR = BASE / "models"
MODEL_DIR.mkdir(exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
print("\n=== 1. ЗАГРУЗКА ДАННЫХ ===")
t0 = time.time()

sessions = load_sessions()

print(f"\nПропуски в сессиях (%):")
miss = (sessions.isnull().mean()*100).round(1).sort_values(ascending=False)
print(miss[miss > 0].to_string())

print(f"\nПериод: {sessions['visit_date'].min()} → {sessions['visit_date'].max()}")
print(f"Уникальных клиентов: {sessions['client_id'].nunique():,}")
print(f"Дублей session_id: {sessions['session_id'].duplicated().sum():,}")

# ─────────────────────────────────────────────────────────────────────────────
print("\n=== 2. АГРЕГАЦИЯ ХИТОВ (займёт ~5–10 мин) ===")
hits_agg = load_hits_target_flags()

# ─────────────────────────────────────────────────────────────────────────────
print("\n=== 3. ПОСТРОЕНИЕ ПРИЗНАКОВ ===")
df = build_features(sessions, hits_agg)

# Free memory
del sessions, hits_agg

# ─────────────────────────────────────────────────────────────────────────────
print("\n=== 4. EDA — ГРАФИКИ ===")

conv_rate = df["target"].mean()
n_conv    = int(df["target"].sum())
n_total   = len(df)

# 4.1 Баланс классов
fig, ax = plt.subplots(figsize=(5, 3.5))
counts = df["target"].value_counts()
bars = ax.bar(["Нет конверсии", "Конверсия"], counts.values,
               color=["#4C72B0", "#DD8452"], edgecolor="white", width=0.5)
for b in bars:
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 500,
            f"{b.get_height():,}", ha="center", va="bottom", fontsize=10)
ax.set_title(f"Баланс классов (CR = {conv_rate:.2%})", fontsize=12)
ax.set_ylabel("Кол-во сессий")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
plt.tight_layout()
plt.savefig(PLOTS / "01_class_balance.png")
plt.close()
print("  ✓ 01_class_balance.png")

# 4.2 CR по типу устройства
conv_device = (df.groupby("device_category")["target"]
               .agg(["mean", "count"])
               .rename(columns={"mean": "CR", "count": "Sessions"})
               .sort_values("CR", ascending=False))

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.bar(conv_device.index, conv_device["CR"] * 100,
       color="#4C72B0", edgecolor="white", width=0.5)
for i, (_, row) in enumerate(conv_device.iterrows()):
    ax.text(i, row["CR"]*100 + 0.05, f"{row['CR']*100:.2f}%\n({row['Sessions']:,} сессий)",
            ha="center", va="bottom", fontsize=8)
ax.set_title("Conversion Rate по типу устройства")
ax.set_ylabel("CR (%)")
ax.yaxis.set_major_formatter(mticker.PercentFormatter())
plt.tight_layout()
plt.savefig(PLOTS / "02_cr_device.png")
plt.close()
print("  ✓ 02_cr_device.png")

# 4.3 CR по utm_medium (топ-15)
conv_medium = (df.groupby("utm_medium")["target"]
               .agg(["mean", "count"])
               .rename(columns={"mean": "CR", "count": "Sessions"})
               .query("Sessions > 100")
               .sort_values("CR", ascending=False)
               .head(15))

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.barh(conv_medium.index[::-1], (conv_medium["CR"] * 100)[::-1], color="#4C72B0")
for i, (_, row) in enumerate(conv_medium[::-1].iterrows()):
    ax.text(row["CR"]*100 + 0.01, i, f"{row['CR']*100:.2f}%", va="center", fontsize=8)
ax.set_xlabel("Conversion Rate (%)")
ax.set_title("CR по utm_medium (топ-15, мин. 100 сессий)")
plt.tight_layout()
plt.savefig(PLOTS / "03_cr_medium.png")
plt.close()
print("  ✓ 03_cr_medium.png")

# 4.4 CR по часу дня
conv_hour = df.groupby("hour")["target"].agg(["mean", "count"])

fig, ax1 = plt.subplots(figsize=(11, 3.5))
ax2 = ax1.twinx()
ax1.plot(conv_hour.index, conv_hour["mean"] * 100, marker="o", color="#DD8452", lw=2, label="CR (%)")
ax2.bar(conv_hour.index, conv_hour["count"], alpha=0.3, color="#4C72B0", label="Сессий")
ax1.set_xlabel("Час (0–23)")
ax1.set_ylabel("CR (%)", color="#DD8452")
ax2.set_ylabel("Кол-во сессий", color="#4C72B0")
ax1.set_title("Conversion Rate по часу визита")
ax1.xaxis.set_major_locator(mticker.MultipleLocator(1))
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
plt.tight_layout()
plt.savefig(PLOTS / "04_cr_hour.png")
plt.close()
print("  ✓ 04_cr_hour.png")

# 4.5 Распределение поведенческих признаков
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
pairs = [("log_hit_count", "log(хиты)"),
         ("log_unique_pages", "log(уникальных страниц)"),
         ("log_duration", "log(длительность сессии, с)")]
for ax, (col, title) in zip(axes, pairs):
    for val, color, lbl in [(0, "#4C72B0", "Нет конверсии"), (1, "#DD8452", "Конверсия")]:
        ax.hist(df[df["target"] == val][col].dropna(), bins=40,
                alpha=0.6, color=color, label=lbl, density=True)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7)
plt.suptitle("Поведенческие признаки: конверсия vs нет", fontsize=12)
plt.tight_layout()
plt.savefig(PLOTS / "05_behavioral_features.png")
plt.close()
print("  ✓ 05_behavioral_features.png")

# 4.6 Тепловая карта корреляций
num_cols = ["target", "visit_number", "hit_count", "unique_pages",
            "session_duration_s", "log_hit_count", "log_duration",
            "log_unique_pages", "is_mobile", "is_desktop",
            "is_organic", "is_moscow", "is_returning", "is_weekend"]
num_cols = [c for c in num_cols if c in df.columns]
corr = df[num_cols].corr()

fig, ax = plt.subplots(figsize=(11, 9))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
            center=0, linewidths=0.5, ax=ax, square=True,
            cbar_kws={"shrink": 0.8}, annot_kws={"size": 8})
ax.set_title("Тепловая карта корреляций")
plt.tight_layout()
plt.savefig(PLOTS / "06_correlation_heatmap.png")
plt.close()
print("  ✓ 06_correlation_heatmap.png")

# 4.7 CR по городу (топ-20)
conv_city = (df.groupby("geo_city")["target"]
             .agg(["mean", "count"])
             .rename(columns={"mean": "CR", "count": "Sessions"})
             .query("Sessions > 500")
             .sort_values("CR", ascending=False)
             .head(20))

fig, ax = plt.subplots(figsize=(9, 6))
ax.barh(conv_city.index[::-1], (conv_city["CR"] * 100)[::-1], color="#55A868")
ax.set_xlabel("Conversion Rate (%)")
ax.set_title("CR по городу (топ-20, мин. 500 сессий)")
plt.tight_layout()
plt.savefig(PLOTS / "07_cr_city.png")
plt.close()
print("  ✓ 07_cr_city.png")

# 4.8 Новые vs возвращающиеся
cr_ret = df.groupby("is_returning")["target"].mean()
fig, ax = plt.subplots(figsize=(5, 3.5))
ax.bar(["Новые (1-й визит)", "Возвращающиеся"], cr_ret.values * 100,
       color=["#4C72B0", "#DD8452"], edgecolor="white", width=0.5)
for i, v in enumerate(cr_ret.values):
    ax.text(i, v*100 + 0.05, f"{v*100:.2f}%", ha="center", va="bottom", fontsize=10)
ax.set_title("CR: новые vs возвращающиеся пользователи")
ax.set_ylabel("CR (%)")
plt.tight_layout()
plt.savefig(PLOTS / "08_cr_returning.png")
plt.close()
print("  ✓ 08_cr_returning.png")

# ─────────────────────────────────────────────────────────────────────────────
print("\n=== 5. ОБУЧЕНИЕ МОДЕЛИ ===")

feat_cols = get_feature_columns(df)
X = df[feat_cols]
y = df["target"]

cat_cols = [c for c in feat_cols if str(X[c].dtype) == "category"]
print(f"Признаков: {len(feat_cols)} | Категориальных: {len(cat_cols)}")

# Baseline
baseline_clf = DummyClassifier(strategy="stratified", random_state=42)
baseline_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
baseline_scores = []
for _tr, _val in baseline_cv.split(X, y):
    baseline_clf.fit(X.iloc[_tr], y.iloc[_tr])
    _p = baseline_clf.predict_proba(X.iloc[_val])[:, 1]
    baseline_scores.append(roc_auc_score(y.iloc[_val], _p))
baseline_auc = np.mean(baseline_scores)
print(f"Baseline ROC-AUC: {baseline_auc:.4f}")

# LightGBM
params = dict(
    objective="binary", metric="auc",
    learning_rate=0.05, num_leaves=63, max_depth=-1,
    min_child_samples=50, feature_fraction=0.8,
    bagging_fraction=0.8, bagging_freq=5,
    lambda_l1=0.1, lambda_l2=0.1,
    n_estimators=500, random_state=42, n_jobs=-1, verbose=-1,
)
lgbm = lgb.LGBMClassifier(**params)

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
cv_scores = []
for _fold, (_tr, _val) in enumerate(cv.split(X, y), 1):
    _m = lgb.LGBMClassifier(**params)
    _m.fit(X.iloc[_tr], y.iloc[_tr], categorical_feature=cat_cols)
    _p = _m.predict_proba(X.iloc[_val])[:, 1]
    _s = roc_auc_score(y.iloc[_val], _p)
    cv_scores.append(_s)
    print(f"  Fold {_fold}: AUC = {_s:.4f}")
cv_scores = np.array(cv_scores)
cv_auc = cv_scores.mean()
print(f"LightGBM CV ROC-AUC: {cv_auc:.4f} ± {cv_scores.std():.4f}")

# Hold-out evaluation
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                            random_state=42, stratify=y)
lgbm.fit(X_tr, y_tr, categorical_feature=cat_cols)
y_prob = lgbm.predict_proba(X_te)[:, 1]
test_auc = roc_auc_score(y_te, y_prob)
print(f"Hold-out ROC-AUC: {test_auc:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
print("\n=== 6. ГРАФИКИ МОДЕЛИ ===")

# 6.1 ROC-кривая
fpr, tpr, _ = roc_curve(y_te, y_prob)
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(fpr, tpr, color="#4C72B0", lw=2.5, label=f"LightGBM  AUC = {test_auc:.4f}")
ax.plot([0, 1], [0, 1], "k--", lw=1, label="Случайная модель")
ax.fill_between(fpr, tpr, alpha=0.1, color="#4C72B0")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC-кривая (hold-out 20%)")
ax.legend(fontsize=10)
plt.tight_layout()
plt.savefig(PLOTS / "09_roc_curve.png")
plt.close()
print("  ✓ 09_roc_curve.png")

# 6.2 Feature Importance
fi = pd.Series(lgbm.feature_importances_, index=feat_cols).sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(8, max(4, len(fi) * 0.38)))
fi.plot.barh(ax=ax, color="#4C72B0")
ax.set_title("Feature Importance (split, LightGBM)")
ax.set_xlabel("Importance")
plt.tight_layout()
plt.savefig(PLOTS / "10_feature_importance.png")
plt.close()
print("  ✓ 10_feature_importance.png")

fi.sort_values(ascending=False).to_csv(MODEL_DIR / "feature_importance.csv")

# 6.3 SHAP
try:
    import shap
    sample = X_te.sample(min(3000, len(X_te)), random_state=42)
    explainer = shap.TreeExplainer(lgbm)
    sv = explainer.shap_values(sample)
    if isinstance(sv, list):
        sv = sv[1]

    plt.figure(figsize=(9, 6))
    shap.summary_plot(sv, sample, plot_type="bar", show=False)
    plt.title("SHAP Feature Importance")
    plt.tight_layout()
    plt.savefig(PLOTS / "11_shap_bar.png")
    plt.close()

    plt.figure(figsize=(9, 6))
    shap.summary_plot(sv, sample, show=False)
    plt.title("SHAP Beeswarm")
    plt.tight_layout()
    plt.savefig(PLOTS / "12_shap_beeswarm.png")
    plt.close()
    print("  ✓ 11_shap_bar.png + 12_shap_beeswarm.png")
except Exception as e:
    print(f"  SHAP пропущен: {e}")

# 6.4 Сравнение моделей (bar chart)
model_names = ["Baseline (stratified)", "LightGBM (5-fold CV)", "LightGBM (hold-out)"]
model_aucs  = [baseline_auc, cv_auc, test_auc]

fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(model_names, model_aucs,
              color=["#cccccc", "#4C72B0", "#DD8452"], edgecolor="white", width=0.5)
ax.axhline(0.65, color="red", lw=1.5, ls="--", label="Целевой порог 0.65")
for b, v in zip(bars, model_aucs):
    ax.text(b.get_x() + b.get_width()/2, v + 0.002, f"{v:.4f}",
            ha="center", va="bottom", fontsize=10, fontweight="bold")
ax.set_ylim(0.4, min(1.0, max(model_aucs) + 0.05))
ax.set_ylabel("ROC-AUC")
ax.set_title("Сравнение моделей")
ax.legend()
plt.tight_layout()
plt.savefig(PLOTS / "13_model_comparison.png")
plt.close()
print("  ✓ 13_model_comparison.png")

# ─────────────────────────────────────────────────────────────────────────────
print("\n=== 7. ФИНАЛЬНОЕ ОБУЧЕНИЕ + СОХРАНЕНИЕ ===")

# Use hold-out model (trained on 80% data) — avoids memory-intensive full retrain
# lgbm is already fitted on X_tr in section 5; save it directly
joblib.dump({"model": lgbm, "features": feat_cols}, MODEL_DIR / "model.pkl")

metrics = {
    "baseline_roc_auc":  round(baseline_auc, 6),
    "lgbm_cv_roc_auc":   round(cv_auc, 6),
    "lgbm_cv_std":       round(float(cv_scores.std()), 6),
    "lgbm_holdout_auc":  round(test_auc, 6),
    "n_sessions":        n_total,
    "n_conversions":     n_conv,
    "conversion_rate":   round(conv_rate, 6),
    "n_features":        len(feat_cols),
    "target_threshold":  0.65,
    "elapsed_s":         round(time.time() - t0, 1),
}
with open(MODEL_DIR / "metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print(f"\n{'='*50}")
print(f"  Baseline ROC-AUC:        {baseline_auc:.4f}")
print(f"  LightGBM (CV):           {cv_auc:.4f} ± {cv_scores.std():.4f}")
print(f"  LightGBM (hold-out):     {test_auc:.4f}")
print(f"  Целевой порог:           0.6500")
print(f"  {'✓ МОДЕЛЬ ПРОШЛА ПОРОГ' if test_auc >= 0.65 else '✗ НИЖЕ ПОРОГА'}")
print(f"{'='*50}")
print(f"\nГотово за {(time.time()-t0)/60:.1f} мин.")
print(f"Модель → models/model.pkl")
print(f"Графики → plots/ ({len(list(PLOTS.glob('*.png')))} файлов)")
