"""Step 3: GridSearchCV over a GradientBoostingRegressor.

Output: models/best_params.pkl
"""
from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GridSearchCV

DATA = Path("data/processed_data")
MODELS = Path("models")


def main():
    # 1. Read the settings
    with open("params.yaml") as f:
        params = yaml.safe_load(f)["gridsearch"]

    # 2. Load the scaled training data
    X_train = pd.read_csv(DATA / "X_train_scaled.csv")
    y_train = pd.read_csv(DATA / "y_train.csv").squeeze("columns")

    # 3. Run the grid search
    grid = GridSearchCV(
        estimator=GradientBoostingRegressor(random_state=42),
        param_grid=params["param_grid"],
        cv=params["cv"],
        scoring=params["scoring"],
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)

    # 4. Save only the best parameters (a dict)
    MODELS.mkdir(exist_ok=True)
    joblib.dump(grid.best_params_, MODELS / "best_params.pkl")

    print(f"best params: {grid.best_params_}")
    print(f"best CV MSE: {-grid.best_score_:.4f}")


if __name__ == "__main__":
    main()
