"""Step 4: train the final model with the best parameters.

Output: models/gbr_model.pkl
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

DATA = Path("data/processed_data")
MODELS = Path("models")


def main():
    # 1. Load the best parameters found by the grid search
    best_params = joblib.load(MODELS / "best_params.pkl")

    # 2. Load the scaled training data
    X_train = pd.read_csv(DATA / "X_train_scaled.csv")
    y_train = pd.read_csv(DATA / "y_train.csv").squeeze("columns")

    # 3. Build the model with those parameters and train it
    model = GradientBoostingRegressor(random_state=42, **best_params)
    model.fit(X_train, y_train)

    # 4. Save the trained model
    joblib.dump(model, MODELS / "gbr_model.pkl")
    print(f"model trained with {best_params} and saved")


if __name__ == "__main__":
    main()
