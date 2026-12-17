
import json
import joblib
import pandas as pd

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    confusion_matrix,
    classification_report,
    average_precision_score
)

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models" / "classification"
REPORT_DIR = ROOT / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("\n========== RANDOM FOREST THRESHOLD OPTIMIZATION ==========\n")

    X_train = pd.read_csv(DATA_DIR / "X_train.csv")
    X_test = pd.read_csv(DATA_DIR / "X_test.csv")

    y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()
    y_test = pd.read_csv(DATA_DIR / "y_test.csv").squeeze()

    # Create validation data from training data
    X_subtrain, X_val, y_subtrain, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.20,
        random_state=42,
        stratify=y_train
    )

    # Train temporary model for threshold selection
    validation_model = RandomForestClassifier(
        n_estimators=300,
        max_depth=15,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )

    validation_model.fit(X_subtrain, y_subtrain)

    val_probabilities = validation_model.predict_proba(X_val)[:, 1]

    # Find threshold maximizing F2 score
    precision, recall, thresholds = precision_recall_curve(
        y_val,
        val_probabilities
    )

    f2_scores = (
        5 * precision[:-1] * recall[:-1]
        / (4 * precision[:-1] + recall[:-1] + 1e-12)
    )

    best_index = f2_scores.argmax()
    best_threshold = float(thresholds[best_index])

    print("Selected threshold:", round(best_threshold, 4))
    print("Validation precision:", round(precision[best_index], 4))
    print("Validation recall:", round(recall[best_index], 4))
    print("Validation F2 score:", round(f2_scores[best_index], 4))

    # Train final model on all training records
    final_model = RandomForestClassifier(
        n_estimators=300,
        max_depth=15,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )

    final_model.fit(X_train, y_train)

    # Evaluate on untouched test data
    test_probabilities = final_model.predict_proba(X_test)[:, 1]
    test_predictions = (
        test_probabilities >= best_threshold
    ).astype(int)

    print("\n========== TEST SET EVALUATION ==========")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, test_predictions))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        test_predictions,
        zero_division=0
    ))

    print("Precision:", round(
        precision_score(y_test, test_predictions, zero_division=0), 4
    ))
    print("Recall:", round(
        recall_score(y_test, test_predictions, zero_division=0), 4
    ))
    print("F1 Score:", round(
        f1_score(y_test, test_predictions, zero_division=0), 4
    ))
    print("PR AUC:", round(
        average_precision_score(y_test, test_probabilities), 4
    ))

    # Save final model and threshold
    joblib.dump(
        final_model,
        MODEL_DIR / "random_forest_tuned.joblib"
    )

    with open(MODEL_DIR / "decision_threshold.json", "w") as file:
        json.dump({"threshold": best_threshold}, file, indent=4)

    print("\n[INFO] Tuned model saved.")
    print("[INFO] Threshold configuration saved.")


if __name__ == "__main__":
    main()

