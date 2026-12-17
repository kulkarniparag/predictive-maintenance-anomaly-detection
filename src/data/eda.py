
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data" / "raw" / "ai4i2020.csv"
REPORT_DIR = ROOT / "reports" / "figures"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("\n========== PREDICTIVE MAINTENANCE EDA ==========\n")

    df = pd.read_csv(DATA_PATH)

    # 1. Dataset overview
    print("1. DATASET SHAPE")
    print(df.shape)

    print("\n2. COLUMN NAMES")
    print(df.columns.tolist())

    print("\n3. DATA TYPES")
    print(df.dtypes)

    # 2. Missing values
    print("\n4. MISSING VALUES")
    print(df.isnull().sum())

    # 3. Duplicate records
    print("\n5. DUPLICATE ROWS")
    print(df.duplicated().sum())

    # 4. Statistical summary
    print("\n6. STATISTICAL SUMMARY")
    print(df.describe().round(2).to_string())

    # 5. Machine failure distribution
    print("\n7. MACHINE FAILURE DISTRIBUTION")
    print(df["Machine failure"].value_counts())

    failure_rate = df["Machine failure"].mean() * 100
    print(f"\nFailure rate: {failure_rate:.2f}%")

    # 6. Failure type distribution
    failure_columns = ["TWF", "HDF", "PWF", "OSF", "RNF"]

    print("\n8. FAILURE TYPE COUNTS")
    print(df[failure_columns].sum().sort_values(ascending=False))

    # 7. Failure distribution chart
    df["Machine failure"].value_counts().sort_index().plot(
        kind="bar",
        figsize=(7, 5),
        title="Machine Failure Distribution",
        xlabel="Machine Failure (0 = No, 1 = Yes)",
        ylabel="Number of Records"
    )

    plt.tight_layout()
    plt.savefig(REPORT_DIR / "failure_distribution.png", dpi=150)
    plt.close()

    # 8. Sensor correlation
    sensor_columns = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "Machine failure"
    ]

    correlation = df[sensor_columns].corr()

    print("\n9. SENSOR CORRELATION WITH MACHINE FAILURE")
    print(
        correlation["Machine failure"]
        .sort_values(ascending=False)
        .round(3)
    )

    plt.figure(figsize=(10, 7))

    plt.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar(label="Correlation")

    plt.xticks(
        range(len(sensor_columns)),
        sensor_columns,
        rotation=45,
        ha="right"
    )

    plt.yticks(range(len(sensor_columns)), sensor_columns)

    plt.title("Sensor Feature Correlation")
    plt.tight_layout()

    plt.savefig(REPORT_DIR / "sensor_correlation.png", dpi=150)
    plt.close()

    print("\n[INFO] EDA completed successfully.")
    print("[INFO] Charts saved in:", REPORT_DIR)


if __name__ == "__main__":
    main()
