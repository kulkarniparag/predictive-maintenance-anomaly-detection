
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "raw" / "ai4i2020.csv"

def main():

    df = pd.read_csv(DATA_PATH)

    failure_columns = ["TWF", "HDF", "PWF", "OSF", "RNF"]

    df["Subtype Count"] = df[failure_columns].sum(axis=1)

    print("\n========== FAILURE LABEL CONSISTENCY ==========\n")

    print("Machine failure distribution:")
    print(df["Machine failure"].value_counts())

    print("\nSubtype flags vs machine failure:")
    print(pd.crosstab(
        df["Machine failure"],
        df["Subtype Count"] > 0,
        rownames=["Machine failure"],
        colnames=["Has subtype flag"]
    ))

    print("\nSubtype flags present, but machine failure is zero:")

    inconsistent = df[
        (df["Machine failure"] == 0) &
        (df["Subtype Count"] > 0)
    ]

    print("Count:", len(inconsistent))

    if not inconsistent.empty:
        print(
            inconsistent[
                ["UDI", "Product ID"] + failure_columns
            ].to_string(index=False)
        )

    print("\nFailure subtype combinations:")
    combinations = (
        df[df["Subtype Count"] > 0]
        .groupby(failure_columns, dropna=False)
        .size()
        .sort_values(ascending=False)
    )

    print(combinations.to_string())

if __name__ == "__main__":
    main()

