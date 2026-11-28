"""Step 5: evaluate the model on the test set.

Output: data/prediction.csv
        metrics/scores.json
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA = Path("data/processed_data")
MODELS = Path("models")
METRICS = Path("metrics")


def main():
    # 1. Load the model and the test data
    model = joblib.load(MODELS / "gbr_model.pkl")
    X_test = pd.read_csv(DATA / "X_test_scaled.csv")
    y_test = pd.read_csv(DATA / "y_test.csv").squeeze("columns")

    # 2. Predict
    y_pred = model.predict(X_test)

    # 3. Save the predictions next to the true values
    predictions = pd.DataFrame({"y_true": y_test, "y_pred": y_pred})
    predictions.to_csv("data/prediction.csv", index=False)

    # 4. Compute the metrics
    mse = mean_squared_error(y_test, y_pred)
    scores = {
        "mse": mse,
        "rmse": mse ** 0.5,
        "mae": mean_absolute_error(y_test, y_pred),
        "r2": r2_score(y_test, y_pred),
    }

    # 5. Save them as JSON
    METRICS.mkdir(exist_ok=True)
    with open(METRICS / "scores.json", "w") as f:
        json.dump(scores, f, indent=4)

    print(json.dumps(scores, indent=4))


if __name__ == "__main__":
    main()
