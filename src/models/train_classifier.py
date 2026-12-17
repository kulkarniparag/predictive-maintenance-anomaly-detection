
import pandas as pd
import joblib

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models" / "classification"
REPORT_DIR = ROOT / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_model(name, model, X_test, y_test):
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    results = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC AUC": roc_auc_score(y_test, probabilities),
        "PR AUC": average_precision_score(y_test, probabilities)
    }

    print(f"\n========== {name.upper()} ==========")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nMetrics:")
    for metric, value in results.items():
        if metric != "Model":
            print(f"{metric}: {value:.4f}")

    return results


def main():
    print("\n========== FAILURE PREDICTION MODEL TRAINING ==========\n")

    # Load preprocessed datasets
    X_train = pd.read_csv(DATA_DIR / "X_train.csv")
    X_test = pd.read_csv(DATA_DIR / "X_test.csv")

    y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()
    y_test = pd.read_csv(DATA_DIR / "y_test.csv").squeeze()

    # Model 1: Logistic Regression baseline
    logistic_model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=42
        ))
    ])

    # Model 2: Random Forest
    random_forest_model = RandomForestClassifier(
        n_estimators=300,
        max_depth=15,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )

    models = {
        "Logistic Regression": logistic_model,
        "Random Forest": random_forest_model
    }

    results = []

    for name, model in models.items():
        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        metrics = evaluate_model(
            name,
            model,
            X_test,
            y_test
        )

        results.append(metrics)

        # Save trained model
        filename = name.lower().replace(" ", "_") + ".joblib"

        joblib.dump(
            model,
            MODEL_DIR / filename
        )

        print(f"\nSaved model: {MODEL_DIR / filename}")

    # Save comparison report
    results_df = pd.DataFrame(results)
    results_df.to_csv(
        REPORT_DIR / "classification_model_comparison.csv",
        index=False
    )

    print("\n========== MODEL COMPARISON ==========")
    print(results_df.round(4).to_string(index=False))

    print("\n[INFO] Model training completed.")
    print("[INFO] Models saved in:", MODEL_DIR)
    print("[INFO] Comparison report saved in:", REPORT_DIR)


if __name__ == "__main__":
    main()
