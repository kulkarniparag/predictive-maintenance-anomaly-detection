
import pandas as pd
import joblib

from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models" / "anomaly"
REPORT_DIR = ROOT / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("\n========== ANOMALY DETECTION ==========\n")

    X_train = pd.read_csv(DATA_DIR / "X_train.csv")
    X_test = pd.read_csv(DATA_DIR / "X_test.csv")

    y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()
    y_test = pd.read_csv(DATA_DIR / "y_test.csv").squeeze()

    # Train only on normal machine records
    X_train_normal = X_train[y_train == 0]

    print("Normal training records:", len(X_train_normal))
    print("Testing records:", len(X_test))

    model = IsolationForest(
        n_estimators=200,
        contamination=0.034,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train_normal)

    # -1 = anomaly, 1 = normal
    raw_predictions = model.predict(X_test)
    predictions = (raw_predictions == -1).astype(int)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    # Save model
    model_path = MODEL_DIR / "isolation_forest.joblib"
    joblib.dump(model, model_path)

    # Save anomaly results
    results = X_test.copy()
    results["Actual Machine Failure"] = y_test.values
    results["Anomaly Prediction"] = predictions
    results["Anomaly Score"] = -model.decision_function(X_test)

    results.to_csv(
        REPORT_DIR / "anomaly_detection_results.csv",
        index=False
    )

    print("\n[INFO] Anomaly detection completed.")
    print("[INFO] Model saved:", model_path)
    print("[INFO] Results saved in:", REPORT_DIR)


if __name__ == "__main__":
    main()

