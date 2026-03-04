"""
train.py — Entraînement des modèles de détection de fraude
Exécuter UNE SEULE FOIS avant de lancer l'app :
    python train.py
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import json

print("📦 Chargement du dataset...")
df = pd.read_csv("transactions.csv")
df["transaction_time"] = pd.to_datetime(df["transaction_time"])
df["hour"] = df["transaction_time"].dt.hour

FEATURES = [
    "account_age_days", "total_transactions_user", "avg_amount_user",
    "amount", "promo_used", "avs_match", "cvv_result", "three_ds_flag",
    "shipping_distance_km", "hour",
    "channel", "merchant_category", "country", "bin_country"
]
CAT_COLS = ["channel", "merchant_category", "country", "bin_country"]

print("🔧 Préparation des features...")
df_ml = df[FEATURES + ["is_fraud"]].copy()

encoders = {}
for col in CAT_COLS:
    le = LabelEncoder()
    df_ml[col] = le.fit_transform(df_ml[col].astype(str))
    encoders[col] = le

X = df_ml[FEATURES]
y = df_ml["is_fraud"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"   Train : {len(X_train):,} | Test : {len(X_test):,}")

# ── Random Forest ──────────────────────────────────────────────────────────────
print("\n🌲 Entraînement Random Forest...")
rf = RandomForestClassifier(
    n_estimators=100, random_state=42,
    n_jobs=-1, class_weight="balanced"
)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_prob = rf.predict_proba(X_test)[:, 1]
rf_auc  = roc_auc_score(y_test, rf_prob)
rf_report = classification_report(y_test, rf_pred, output_dict=True)
print(f"   AUC-ROC  : {rf_auc:.4f}")
print(f"   Précision fraude : {rf_report['1']['precision']:.4f}")
print(f"   Recall fraude    : {rf_report['1']['recall']:.4f}")
print(f"   F1 fraude        : {rf_report['1']['f1-score']:.4f}")

# ── Logistic Regression ────────────────────────────────────────────────────────
print("\n📈 Entraînement Logistic Regression...")
lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)
lr_prob = lr.predict_proba(X_test)[:, 1]
lr_auc  = roc_auc_score(y_test, lr_prob)
lr_report = classification_report(y_test, lr_pred, output_dict=True)
print(f"   AUC-ROC  : {lr_auc:.4f}")
print(f"   Précision fraude : {lr_report['1']['precision']:.4f}")
print(f"   Recall fraude    : {lr_report['1']['recall']:.4f}")
print(f"   F1 fraude        : {lr_report['1']['f1-score']:.4f}")

# ── Sauvegarde ─────────────────────────────────────────────────────────────────
print("\n💾 Sauvegarde des modèles...")
with open("model_rf.pkl", "wb") as f:
    pickle.dump(rf, f)
with open("model_lr.pkl", "wb") as f:
    pickle.dump(lr, f)
with open("encoders.pkl", "wb") as f:
    pickle.dump(encoders, f)

# Sauvegarde des métriques pour affichage dans l'app
metrics = {
    "random_forest": {
        "auc": round(rf_auc, 4),
        "precision": round(rf_report["1"]["precision"], 4),
        "recall": round(rf_report["1"]["recall"], 4),
        "f1": round(rf_report["1"]["f1-score"], 4),
        "confusion_matrix": confusion_matrix(y_test, rf_pred).tolist(),
        "feature_importances": dict(zip(FEATURES, rf.feature_importances_.tolist())),
        "fpr": None, "tpr": None,  # calculés dans l'app
    },
    "logistic_regression": {
        "auc": round(lr_auc, 4),
        "precision": round(lr_report["1"]["precision"], 4),
        "recall": round(lr_report["1"]["recall"], 4),
        "f1": round(lr_report["1"]["f1-score"], 4),
        "confusion_matrix": confusion_matrix(y_test, lr_pred).tolist(),
    },
    "features": FEATURES,
    "cat_cols": CAT_COLS,
    "test_size": len(X_test),
    "train_size": len(X_train),
}
with open("metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

# Sauvegarde des données de test pour les courbes ROC
test_data = pd.DataFrame(X_test)
test_data["y_true"] = y_test.values
test_data["rf_prob"] = rf_prob
test_data["lr_prob"] = lr_prob
test_data.to_parquet("test_results.parquet", index=False)

print("\n✅ Fichiers générés :")
print("   model_rf.pkl        → Random Forest")
print("   model_lr.pkl        → Logistic Regression")
print("   encoders.pkl        → LabelEncoders")
print("   metrics.json        → Métriques d'évaluation")
print("   test_results.parquet→ Données de test (courbes ROC)")
print("\n🚀 Lance maintenant : streamlit run app.py")
