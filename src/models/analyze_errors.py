
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = ROOT / "reports"

INPUT_PATH = REPORT_DIR / "classifier_test_predictions.csv"


def main():

    print("\n========== PREDICTION ERROR ANALYSIS ==========\n")

    df = pd.read_csv(INPUT_PATH)

    sensor_columns = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]"
    ]

    # Group records by prediction outcome
    print("1. PREDICTION OUTCOME COUNTS")
    print(df["Prediction Result"].value_counts())

    print("\n2. SENSOR AVERAGES BY OUTCOME")

    summary = df.groupby("Prediction Result")[
        sensor_columns + ["Failure Probability"]
    ].mean().round(2)

    print(summary.to_string())

    # Analyze missed failures
    missed = df[df["Prediction Result"] == "False Negative"]

    print("\n3. MISSED FAILURE ANALYSIS")
    print("Total missed failures:", len(missed))

    if not missed.empty:
        print(
            missed[
                sensor_columns + ["Failure Probability"]
            ].describe().round(2).to_string()
        )

    # Analyze false alarms
    false_alarms = df[
        df["Prediction Result"] == "False Positive"
    ]

    print("\n4. FALSE ALARM ANALYSIS")
    print("Total false alarms:", len(false_alarms))

    if not false_alarms.empty:
        print(
            false_alarms[
                sensor_columns + ["Failure Probability"]
            ].describe().round(2).to_string()
        )

    # Save grouped summary
    summary.to_csv(
        REPORT_DIR / "error_analysis_summary.csv"
    )

    print("\n[INFO] Error analysis completed.")
    print("[INFO] Summary saved to reports/error_analysis_summary.csv")


if __name__ == "__main__":
    main()

