
import json
import joblib
import pandas as pd

from pathlib import Path
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score
)

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models" / "classification"
REPORT_DIR = ROOT / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    print("\n========== MODEL VALIDATION ==========\n")

    # Load test data
    X_test = pd.read_csv(DATA_DIR / "X_test.csv")
    y_test = pd.read_csv(DATA_DIR / "y_test.csv").squeeze()

    # Load tuned model
    model = joblib.load(
        MODEL_DIR / "random_forest_tuned.joblib"
    )

    # Load optimized threshold
    with open(
        MODEL_DIR / "decision_threshold.json"
    ) as file:
        threshold = json.load(file)["threshold"]

    # Generate predictions
    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    # Evaluation
    print("Total test records:", len(X_test))
    print("Decision threshold:", round(threshold, 4))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    print("\nKey Metrics:")
    print("Accuracy:", round(
        accuracy_score(y_test, predictions), 4
    ))
    print("Precision:", round(
        precision_score(y_test, predictions, zero_division=0), 4
    ))
    print("Recall:", round(
        recall_score(y_test, predictions, zero_division=0), 4
    ))
    print("F1 Score:", round(
        f1_score(y_test, predictions, zero_division=0), 4
    ))
    print("ROC AUC:", round(
        roc_auc_score(y_test, probabilities), 4
    ))
    print("PR AUC:", round(
        average_precision_score(y_test, probabilities), 4
    ))

    # Build detailed prediction report
    results = X_test.copy()

    results["Actual Failure"] = y_test.values
    results["Predicted Failure"] = predictions
    results["Failure Probability"] = probabilities

    results["Prediction Result"] = "Correct"

    results.loc[
        (results["Actual Failure"] == 1) &
        (results["Predicted Failure"] == 0),
        "Prediction Result"
    ] = "False Negative"

    results.loc[
        (results["Actual Failure"] == 0) &
        (results["Predicted Failure"] == 1),
        "Prediction Result"
    ] = "False Positive"

    results.loc[
        (results["Actual Failure"] == 1) &
        (results["Predicted Failure"] == 1),
        "Prediction Result"
    ] = "True Positive"

    results.loc[
        (results["Actual Failure"] == 0) &
        (results["Predicted Failure"] == 0),
        "Prediction Result"
    ] = "True Negative"

    # Save all predictions
    results.to_csv(
        REPORT_DIR / "classifier_test_predictions.csv",
        index=False
    )

    # Save incorrect predictions separately
    errors = results[
        results["Prediction Result"].isin(
            ["False Positive", "False Negative"]
        )
    ]

    errors.to_csv(
        REPORT_DIR / "classifier_prediction_errors.csv",
        index=False
    )

    print("\nPrediction result distribution:")
    print(results["Prediction Result"].value_counts())

    print("\nIncorrect predictions:", len(errors))
    print("Missed failures:", 
          (results["Prediction Result"] == "False Negative").sum())
    print("False alarms:",
          (results["Prediction Result"] == "False Positive").sum())

    print("\n[INFO] Validation completed.")
    print("[INFO] Full predictions saved to reports/")
    print("[INFO] Prediction errors saved to reports/")


if __name__ == "__main__":
    main()

