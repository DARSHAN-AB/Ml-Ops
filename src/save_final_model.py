import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor


# ============================================================
# 1. LOAD TRAINING DATA
# ============================================================

X_train = pd.read_csv("data/X_train.csv")
y_train = pd.read_csv("data/y_train.csv").squeeze()

print("=" * 60)
print("FINAL MODEL TRAINING")
print("=" * 60)

print("\nTraining data:", X_train.shape)
print("Target data:", y_train.shape)


# ============================================================
# 2. CREATE FINAL MODEL
# ============================================================

model = RandomForestRegressor(
    n_estimators=200,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)


# ============================================================
# 3. TRAIN ON TRAINING DATA
# ============================================================

print("\nTraining final Random Forest...")

model.fit(X_train, y_train)

print("Training completed.")


# ============================================================
# 4. SAVE MODEL
# ============================================================

joblib.dump(
    model,
    "models/agricultural_yield_model.pkl"
)


# ============================================================
# 5. SAVE FEATURE NAMES
# ============================================================

feature_names = X_train.columns.tolist()

joblib.dump(
    feature_names,
    "models/feature_names.pkl"
)


# ============================================================
# 6. DISPLAY INFORMATION
# ============================================================

print("\nModel configuration:")
print("Algorithm: Random Forest Regressor")
print("n_estimators: 200")
print("max_depth: 15")
print("random_state: 42")

print("\nNumber of features:", len(feature_names))

print("\nSaved files:")
print("models/agricultural_yield_model.pkl")
print("models/feature_names.pkl")

print("\n" + "=" * 60)
print("FINAL MODEL SAVED SUCCESSFULLY")
print("=" * 60)