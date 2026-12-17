
import json
import joblib
import pandas as pd

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

CLASSIFICATION_DIR = ROOT / "models" / "classification"
ANOMALY_DIR = ROOT / "models" / "anomaly"
DIAGNOSTIC_DIR = ROOT / "models" / "diagnostics"

FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Type_L",
    "Type_M"
]

DIAGNOSTIC_MODELS = {
    "TWF": "twf_model.joblib",
    "HDF": "hdf_model.joblib",
    "PWF": "pwf_model.joblib",
    "OSF": "osf_model.joblib"
}


class PredictiveMaintenanceEngine:

    def __init__(self):

        self.failure_model = joblib.load(
            CLASSIFICATION_DIR / "random_forest_tuned.joblib"
        )

        self.anomaly_model = joblib.load(
            ANOMALY_DIR / "isolation_forest.joblib"
        )

        with open(
            CLASSIFICATION_DIR / "decision_threshold.json",
            "r"
        ) as file:
            self.threshold = json.load(file)["threshold"]

        self.diagnostic_models = {
            name: joblib.load(DIAGNOSTIC_DIR / filename)
            for name, filename in DIAGNOSTIC_MODELS.items()
        }

    def prepare_input(self, sensor_data):

        machine_type = sensor_data["Type"]

        if machine_type not in ["L", "M", "H"]:
            raise ValueError("Machine Type must be L, M, or H.")

        data = {
            "Air temperature [K]": sensor_data["Air temperature [K]"],
            "Process temperature [K]": sensor_data["Process temperature [K]"],
            "Rotational speed [rpm]": sensor_data["Rotational speed [rpm]"],
            "Torque [Nm]": sensor_data["Torque [Nm]"],
            "Tool wear [min]": sensor_data["Tool wear [min]"],
            "Type_L": int(machine_type == "L"),
            "Type_M": int(machine_type == "M")
        }

        X = pd.DataFrame([data], columns=FEATURES)

        if not all(
            pd.notna(value) for value in X.iloc[0]
        ):
            raise ValueError("Sensor readings must be valid numbers.")

        if not all(
            value >= 0 for value in X.iloc[0]
        ):
            raise ValueError("Sensor readings cannot be negative.")

        return X

    def predict(self, sensor_data):

        X = self.prepare_input(sensor_data)

        # Overall machine failure prediction
        failure_probability = float(
            self.failure_model.predict_proba(X)[0][1]
        )

        failure_prediction = int(
            failure_probability >= self.threshold
        )

        # Independent anomaly detection
        anomaly_prediction = int(
            self.anomaly_model.predict(X)[0] == -1
        )

        anomaly_score = float(
            self.anomaly_model.decision_function(X)[0]
        )

        # Failure mechanism diagnostic predictions
        diagnostics = {}

        for name, model in self.diagnostic_models.items():

            probability = float(
                model.predict_proba(X)[0][1]
            )

            diagnostics[name] = {
                "probability": round(probability, 4),
                "experimental_signal": name == "TWF"
            }

        # Initial risk categorization
        if failure_probability >= 0.70:
            risk_level = "HIGH"

        elif failure_prediction == 1:
            risk_level = "MEDIUM"

        else:
            risk_level = "LOW"

        # Maintenance recommendation
        if risk_level == "HIGH":
            recommendation = (
                "Prioritize maintenance inspection. "
                "The predicted failure probability is high."
            )

        elif risk_level == "MEDIUM":
            recommendation = (
                "Schedule a maintenance inspection "
                "and monitor the machine closely."
            )

        else:
            recommendation = (
                "Continue routine monitoring and "
                "scheduled preventive maintenance."
            )

        if anomaly_prediction:
            recommendation += (
                " An unusual sensor pattern was also detected."
            )

        return {
            "failure_probability": round(failure_probability, 4),
            "failure_prediction": failure_prediction,
            "decision_threshold": self.threshold,
            "anomaly_detected": anomaly_prediction,
            "anomaly_score": round(anomaly_score, 4),
            "risk_level": risk_level,
            "diagnostics": diagnostics,
            "recommendation": recommendation
        }


if __name__ == "__main__":

    engine = PredictiveMaintenanceEngine()

    sample_machine = {
        "Air temperature [K]": 300.5,
        "Process temperature [K]": 310.2,
        "Rotational speed [rpm]": 1500,
        "Torque [Nm]": 45,
        "Tool wear [min]": 180,
        "Type": "M"
    }

    result = engine.predict(sample_machine)

    print("\n========== UNIFIED MACHINE ASSESSMENT ==========\n")

    for key, value in result.items():
        print(f"{key}: {value}")

