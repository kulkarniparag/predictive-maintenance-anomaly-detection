
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data" / "raw" / "ai4i2020.csv"
PROCESSED_DIR = ROOT / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("\n========== DATA PREPROCESSING ==========\n")

    df = pd.read_csv(DATA_PATH)

    # Separate features and target
    target = "Machine failure"

    excluded_columns = [
        "UDI",
        "Product ID",
        "TWF",
        "HDF",
        "PWF",
        "OSF",
        "RNF",
        target
    ]

    X = df.drop(columns=excluded_columns)
    y = df[target]

    # Encode categorical feature
    X = pd.get_dummies(
        X,
        columns=["Type"],
        drop_first=True,
        dtype=int
    )

    # Stratified train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Save processed datasets
    X_train.to_csv(PROCESSED_DIR / "X_train.csv", index=False)
    X_test.to_csv(PROCESSED_DIR / "X_test.csv", index=False)

    y_train.to_csv(PROCESSED_DIR / "y_train.csv", index=False)
    y_test.to_csv(PROCESSED_DIR / "y_test.csv", index=False)

    print("Feature columns:")
    print(X.columns.tolist())

    print("\nTraining data shape:", X_train.shape)
    print("Testing data shape:", X_test.shape)

    print("\nTraining target distribution:")
    print(y_train.value_counts())

    print("\nTesting target distribution:")
    print(y_test.value_counts())

    print("\n[INFO] Preprocessing completed.")
    print("[INFO] Files saved in:", PROCESSED_DIR)


if __name__ == "__main__":
    main()
