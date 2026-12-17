
import joblib
import pandas as pd

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    classification_report
)

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data" / "raw" / "ai4i2020.csv"
MODEL_DIR = ROOT / "models" / "diagnostics"
REPORT_DIR = ROOT / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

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

    print("\n========== FAILURE DIAGNOSTIC TRAINING ==========\n")

    df = pd.read_csv(DATA_PATH)

    X = df[FEATURES].copy()
    X = pd.get_dummies(
        X,
        columns=["Type"],
        drop_first=True,
        dtype=int
    )

    Y = df[TARGETS].copy()

    # Shared train/test split for all four targets
    X_train, X_test, Y_train, Y_test = train_test_split(
        X,
        Y,
        test_size=0.20,
        random_state=42,
        stratify=df["Machine failure"]
    )

    all_results = []

    for target in TARGETS:

        print(f"\n========== {target} DIAGNOSTIC MODEL ==========")

        y_train = Y_train[target]
        y_test = Y_test[target]

        print("Training positive records:", int(y_train.sum()))
        print("Testing positive records:", int(y_test.sum()))

        model = RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        )

        model.fit(X_train, y_train)

        probabilities = model.predict_proba(X_test)[:, 1]

        # Initial diagnostic threshold
        predictions = (probabilities >= 0.50).astype(int)

        precision = precision_score(
            y_test, predictions, zero_division=0
        )

        recall = recall_score(
            y_test, predictions, zero_division=0
        )

        f1 = f1_score(
            y_test, predictions, zero_division=0
        )

        pr_auc = average_precision_score(
            y_test, probabilities
        )

        print("\nClassification report:")
        print(classification_report(
            y_test,
            predictions,
            zero_division=0
        ))

        print("Precision:", round(precision, 4))
        print("Recall:", round(recall, 4))
        print("F1 Score:", round(f1, 4))
        print("PR AUC:", round(pr_auc, 4))

        joblib.dump(
            model,
            MODEL_DIR / f"{target.lower()}_model.joblib"
        )

        all_results.append({
            "Failure Type": target,
            "Training Positives": int(y_train.sum()),
            "Testing Positives": int(y_test.sum()),
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1,
            "PR AUC": pr_auc
        })

    results_df = pd.DataFrame(all_results)

    results_df.to_csv(
        REPORT_DIR / "diagnostic_model_comparison.csv",
        index=False
    )

    print("\n========== DIAGNOSTIC MODEL COMPARISON ==========")
    print(results_df.round(4).to_string(index=False))

    print("\n[INFO] All four diagnostic models trained.")
    print("[INFO] Models saved in:", MODEL_DIR)
    print("[INFO] Comparison saved in:", REPORT_DIR)


if __name__ == "__main__":
    main()

