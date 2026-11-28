"""Step 2: standardize features (fit on train only, to avoid leakage).

Output: data/processed_data/{X_train_scaled,X_test_scaled}.csv
"""
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import StandardScaler

DATA = Path("data/processed_data")


def main():
    # 1. Load the split features
    X_train = pd.read_csv(DATA / "X_train.csv")
    X_test = pd.read_csv(DATA / "X_test.csv")

    # 2. Fit on train, apply to both
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 3. The scaler returns numpy arrays, so put the column names back
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns)

    # 4. Save
    X_train_scaled.to_csv(DATA / "X_train_scaled.csv", index=False)
    X_test_scaled.to_csv(DATA / "X_test_scaled.csv", index=False)

    print("scaled data saved")


if __name__ == "__main__":
    main()
