
import json
import joblib
import pandas as pd

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

CLASSIFICATION_DIR = ROOT / "models" / "classification"
ANOMALY_DIR = ROOT / "models" / "anomaly"

# Load trained models
failure_model = joblib.load(
    CLASSIFICATION_DIR / "random_forest_tuned.joblib"
)

anomaly_model = joblib.load(
    ANOMALY_DIR / "isolation_forest.joblib"
)

# Load optimized decision threshold
with open(
    CLASSIFICATION_DIR / "decision_threshold.json",
    "r"
) as file:
    threshold = json.load(file)["threshold"]


FEATURE_COLUMNS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Type_L",
    "Type_M"
]


def assess_machine(sensor_data):
    """
    Assess machine failure probability and anomaly status.

    sensor_data must contain all seven model features.
    """

    input_df = pd.DataFrame(
        [sensor_data],
        columns=FEATURE_COLUMNS
    )

    # Failure prediction
    failure_probability = float(
        failure_model.predict_proba(input_df)[0][1]
    )

    failure_prediction = int(
        failure_probability >= threshold
    )

    # Anomaly detection
    anomaly_prediction = int(
        anomaly_model.predict(input_df)[0] == -1
    )

    anomaly_score = float(
        -anomaly_model.decision_function(input_df)[0]
    )

    # Risk classification based on failure probability
    if failure_probability >= 0.70:
        risk_level = "HIGH"
        recommendation = "Prioritize machine inspection."
    elif failure_probability >= threshold:
        risk_level = "MEDIUM"
        recommendation = "Schedule preventive maintenance."
    else:
        risk_level = "LOW"
        recommendation = "Continue routine monitoring."

    # Add independent anomaly warning
    if anomaly_prediction:
        recommendation += " Unusual sensor behaviour detected; investigate readings."

    return {
        "failure_probability": round(failure_probability, 4),
        "failure_prediction": failure_prediction,
        "anomaly_detected": anomaly_prediction,
        "anomaly_score": round(anomaly_score, 4),
        "risk_level": risk_level,
        "recommendation": recommendation
    }


if __name__ == "__main__":

    # Example machine sensor readings
    sample_machine = {
        "Air temperature [K]": 300.0,
        "Process temperature [K]": 310.0,
        "Rotational speed [rpm]": 1500,
        "Torque [Nm]": 45.0,
        "Tool wear [min]": 120,
        "Type_L": 0,
        "Type_M": 1
    }

    result = assess_machine(sample_machine)

    print("\n========== MACHINE RISK ASSESSMENT ==========\n")

    for key, value in result.items():
        print(f"{key}: {value}")

