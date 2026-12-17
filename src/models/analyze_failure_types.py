
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data" / "raw" / "ai4i2020.csv"
REPORT_DIR = ROOT / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    print("\n========== FAILURE MECHANISM ANALYSIS ==========\n")

    df = pd.read_csv(DATA_PATH)

    failure_types = ["TWF", "HDF", "PWF", "OSF", "RNF"]

    sensor_columns = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]"
    ]

    # Count failure mechanisms
    print("1. FAILURE TYPE COUNTS")

    print(
        df[failure_types]
        .sum()
        .sort_values(ascending=False)
    )

    # Sensor averages for each failure mechanism
    summaries = []

    print("\n2. SENSOR AVERAGES BY FAILURE TYPE")

    for failure_type in failure_types:

        subset = df[df[failure_type] == 1]

        if subset.empty:
            continue

        print(f"\n{failure_type}: {len(subset)} records")

        summary = subset[sensor_columns].mean().round(2)

        print(summary)

        row = summary.to_dict()
        row["Failure Type"] = failure_type
        row["Records"] = len(subset)

        summaries.append(row)

    # Analyze overlapping failure mechanisms
    print("\n3. FAILURE TYPE OVERLAP")

    overlap = df[failure_types].sum(axis=1)

    print(overlap.value_counts().sort_index())

    # Save report
    summary_df = pd.DataFrame(summaries)

    summary_df.to_csv(
        REPORT_DIR / "failure_type_sensor_analysis.csv",
        index=False
    )

    print("\n[INFO] Failure mechanism analysis completed.")
    print("[INFO] Report saved in reports/")


if __name__ == "__main__":
    main()

