import pandas as pd
import numpy as np
import wandb

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ============================================================
# 1. LOAD DATA
# ============================================================

X_train = pd.read_csv("data/X_train.csv")
X_test = pd.read_csv("data/X_test.csv")

y_train = pd.read_csv("data/y_train.csv").squeeze()
y_test = pd.read_csv("data/y_test.csv").squeeze()


# ============================================================
# 2. EXPERIMENT CONFIGURATIONS
# ============================================================

experiments = [
    {
        "name": "rf-experiment-1",
        "n_estimators": 100,
        "max_depth": 10
    },
    {
        "name": "rf-experiment-2",
        "n_estimators": 200,
        "max_depth": 15
    },
    {
        "name": "rf-experiment-3",
        "n_estimators": 300,
        "max_depth": 20
    }
]


# ============================================================
# 3. RUN EXPERIMENTS
# ============================================================

for experiment in experiments:

    print("\n" + "=" * 60)
    print(f"RUNNING: {experiment['name']}")
    print("=" * 60)

    # --------------------------------------------------------
    # Start W&B run
    # --------------------------------------------------------

    wandb.init(
        project="agricultural-yield-prediction",
        name=experiment["name"],
        config={
            "model": "RandomForestRegressor",
            "n_estimators": experiment["n_estimators"],
            "max_depth": experiment["max_depth"],
            "random_state": 42,
            "test_size": 0.20
        }
    )

    # --------------------------------------------------------
    # Create model
    # --------------------------------------------------------

    model = RandomForestRegressor(
        n_estimators=experiment["n_estimators"],
        max_depth=experiment["max_depth"],
        random_state=42,
        n_jobs=-1
    )

    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------

    model.fit(X_train, y_train)

    # --------------------------------------------------------
    # Predict
    # --------------------------------------------------------

    predictions = model.predict(X_test)

    # --------------------------------------------------------
    # Calculate metrics
    # --------------------------------------------------------

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions
        )
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print(f"n_estimators: {experiment['n_estimators']}")
    print(f"max_depth:    {experiment['max_depth']}")
    print(f"MAE:          {mae:.4f}")
    print(f"RMSE:         {rmse:.4f}")
    print(f"R²:           {r2:.4f}")

    # --------------------------------------------------------
    # Log metrics to W&B
    # --------------------------------------------------------

    wandb.log({
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    # --------------------------------------------------------
    # Finish run
    # --------------------------------------------------------

    wandb.finish()


print("\n" + "=" * 60)
print("ALL W&B EXPERIMENTS COMPLETED")
print("=" * 60)