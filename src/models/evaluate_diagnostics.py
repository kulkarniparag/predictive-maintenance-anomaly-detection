
import joblib
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data" / "raw" / "ai4i2020.csv"
MODEL_DIR = ROOT / "models" / "diagnostics"
REPORT_DIR = ROOT / "reports"

TARGETS = ["TWF", "HDF", "PWF", "OSF"]

FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Type"
]


def main():

    df = pd.read_csv(DATA_PATH)

    X = pd.get_dummies(
        df[FEATURES],
        columns=["Type"],
        drop_first=True,
        dtype=int
    )

    Y = df[TARGETS]

    X_train, X_test, Y_train, Y_test = train_test_split(
        X,
        Y,
        test_size=0.20,
        random_state=42,
        stratify=df["Machine failure"]
    )

    results = []

    print("\n========== DIAGNOSTIC THRESHOLD ANALYSIS ==========\n")

    for target in TARGETS:

        model = joblib.load(
            MODEL_DIR / f"{target.lower()}_model.joblib"
        )

        probabilities = model.predict_proba(X_test)[:, 1]
        y_test = Y_test[target]

        print(f"\n========== {target} ==========")

        best_f1 = -1
        best_threshold = None

        for threshold in [0.05, 0.10, 0.15, 0.20,
                          0.25, 0.30, 0.40, 0.50]:

            predictions = (probabilities >= threshold).astype(int)

            precision = precision_score(
                y_test, predictions, zero_division=0
            )

            recall = recall_score(
                y_test, predictions, zero_division=0
            )

            f1 = f1_score(
                y_test, predictions, zero_division=0
            )

            print(
                f"Threshold: {threshold:.2f} | "
                f"Precision: {precision:.3f} | "
                f"Recall: {recall:.3f} | "
                f"F1: {f1:.3f}"
            )

            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold

        results.append({
            "Failure Type": target,
            "Best F1 Threshold": best_threshold,
            "Best F1": best_f1,
            "PR AUC": average_precision_score(
                y_test, probabilities
            )
        })

    result_df = pd.DataFrame(results)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    result_df.to_csv(
        REPORT_DIR / "diagnostic_threshold_analysis.csv",
        index=False
    )

    print("\n========== BEST THRESHOLD SUMMARY ==========")
    print(result_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

