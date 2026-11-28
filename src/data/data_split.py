"""Step 1: split raw data into train/test sets.

Output: data/processed_data/{X_train,X_test,y_train,y_test}.csv
"""
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

RAW = Path("data/raw_data/raw.csv")
OUT = Path("data/processed_data")
TARGET = "silica_concentrate"


def main():
    # 1. Read the settings from params.yaml
    with open("params.yaml") as f:
        params = yaml.safe_load(f)["split"]

    # 2. Load data and drop the timestamp (not a feature)
    df = pd.read_csv(RAW)
    df = df.drop(columns=["date"])

    # 3. Separate features (X) from target (y)
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    # 4. Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=params["test_size"],
        random_state=params["random_state"],
    )

    # 5. Save the 4 datasets
    OUT.mkdir(parents=True, exist_ok=True)
    X_train.to_csv(OUT / "X_train.csv", index=False)
    X_test.to_csv(OUT / "X_test.csv", index=False)
    y_train.to_csv(OUT / "y_train.csv", index=False)
    y_test.to_csv(OUT / "y_test.csv", index=False)

    print(f"train: {X_train.shape}, test: {X_test.shape}")


if __name__ == "__main__":
    main()
