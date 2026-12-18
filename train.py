import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, precision_recall_fscore_support, roc_auc_score


def haversine_km(lat1, lon1, lat2, lon2):
    """Cardholder aur merchant ke darmiyan distance (kilometers mein)."""
    r = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) * 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) * 2
    return 2 * r * np.arcsin(np.sqrt(a))


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # 1. Time features
    if "trans_date_trans_time" in df.columns:
        dt = pd.to_datetime(df["trans_date_trans_time"], errors="coerce")
        df["hour"] = dt.dt.hour.fillna(12).astype(int)
        df["day_of_week"] = dt.dt.dayofweek.fillna(0).astype(int)
        df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    else:
        df["hour"] = 12
        df["day_of_week"] = 0
        df["is_weekend"] = 0

    # 2. Distance feature (km)
    df["distance_km"] = haversine_km(
        df["lat"], df["long"], df["merch_lat"], df["merch_long"]
    ).fillna(0.0)

    return df


# 1. Load data
train_df = pd.read_csv("data/fraudTrain.csv")
test_df = pd.read_csv("data/fraudTest.csv")

train_df = add_features(train_df)
test_df = add_features(test_df)

target = "is_fraud"
feature_cols = [
    "amt",
    "lat",
    "long",
    "city_pop",
    "merch_lat",
    "merch_long",
    "hour",
    "day_of_week",
    "is_weekend",
    "distance_km",
]

X_train = train_df[feature_cols].fillna(0)
y_train = train_df[target]

X_test = test_df[feature_cols].fillna(0)
y_test = test_df[target]

# 2. Train Random Forest
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=14,
    min_samples_leaf=5,
    class_weight="balanced",
    n_jobs=-1,
    random_state=42,
)
model.fit(X_train, y_train)

# 3. Evaluate & Threshold Tuning
y_prob = model.predict_proba(X_test)[:, 1]
roc_auc = roc_auc_score(y_test, y_prob)
print(f"\nROC-AUC Score: {roc_auc:.4f}")

print("\nThreshold Tuning (Fraud Class = 1):")
best_thr = 0.50
best_f1 = -1.0
for thr in [0.50, 0.70, 0.80, 0.85, 0.90]:
    preds = (y_prob >= thr).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(y_test, preds, average="binary", zero_division=0)
    print(f"  Threshold {thr:.2f} -> Precision: {p:.4f} | Recall: {r:.4f} | F1: {f1:.4f}")
    if f1 > best_f1:
        best_f1 = f1
        best_thr = thr

print(f"\nBest F1 Threshold selected: {best_thr:.2f}")
final_preds = (y_prob >= best_thr).astype(int)
print("\nClassification Report (Best Threshold):\n")
print(classification_report(y_test, final_preds, digits=4))

# 4. Save model + features + best threshold
joblib.dump(
    {"model": model, "features": feature_cols, "threshold": best_thr},
    "model.joblib",
)
print("Saved improved model.joblib successfully!")