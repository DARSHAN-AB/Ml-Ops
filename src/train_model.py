import pandas as pd
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import joblib


# ============================================================
# 1. LOAD PROCESSED DATA
# ============================================================

X_train = pd.read_csv("data/X_train.csv")
X_test = pd.read_csv("data/X_test.csv")

y_train = pd.read_csv("data/y_train.csv").squeeze()
y_test = pd.read_csv("data/y_test.csv").squeeze()

print("=" * 60)
print("AGRICULTURAL YIELD MODEL TRAINING")
print("=" * 60)

print("\nTraining data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)


# ============================================================
# 2. FUNCTION TO EVALUATE MODEL
# ============================================================

def evaluate_model(model, model_name):

    print("\n" + "-" * 60)
    print(f"TRAINING: {model_name}")
    print("-" * 60)

    # Train
    model.fit(X_train, y_train)

    # Predict
    predictions = model.predict(X_test)

    # Metrics
    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(y_test, predictions)

    print(f"MAE  : {mae:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"R²   : {r2:.4f}")

    return model, mae, rmse, r2


# ============================================================
# 3. MODEL 1 — LINEAR REGRESSION
# ============================================================

linear_model = LinearRegression()

linear_model, linear_mae, linear_rmse, linear_r2 = evaluate_model(
    linear_model,
    "Linear Regression"
)


# ============================================================
# 4. MODEL 2 — RANDOM FOREST
# ============================================================

random_forest = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

random_forest, rf_mae, rf_rmse, rf_r2 = evaluate_model(
    random_forest,
    "Random Forest Regressor"
)


# ============================================================
# 5. MODEL COMPARISON
# ============================================================

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

print(
    f"\n{'Model':<25}"
    f"{'MAE':>12}"
    f"{'RMSE':>12}"
    f"{'R²':>12}"
)

print("-" * 61)

print(
    f"{'Linear Regression':<25}"
    f"{linear_mae:>12.4f}"
    f"{linear_rmse:>12.4f}"
    f"{linear_r2:>12.4f}"
)

print(
    f"{'Random Forest':<25}"
    f"{rf_mae:>12.4f}"
    f"{rf_rmse:>12.4f}"
    f"{rf_r2:>12.4f}"
)


# ============================================================
# 6. SELECT BEST MODEL BASED ON R²
# ============================================================

if rf_r2 > linear_r2:
    best_model = random_forest
    best_model_name = "Random Forest"
    best_r2 = rf_r2
else:
    best_model = linear_model
    best_model_name = "Linear Regression"
    best_r2 = linear_r2


print("\nBest model:", best_model_name)
print(f"Best R²: {best_r2:.4f}")


# ============================================================
# 7. SAVE BEST MODEL
# ============================================================

joblib.dump(
    best_model,
    "models/agricultural_yield_model.pkl"
)

print("\nBest model saved to:")
print("models/agricultural_yield_model.pkl")

print("\n" + "=" * 60)
print("MODEL TRAINING COMPLETED")
print("=" * 60)