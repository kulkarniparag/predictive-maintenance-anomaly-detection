
import joblib
import pandas as pd

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = ROOT / "models" / "diagnostics"
REPORT_DIR = ROOT / "reports"

TARGETS = ["TWF", "HDF", "PWF", "OSF"]


def main():

    all_importance = []

    print("\n========== DIAGNOSTIC FEATURE IMPORTANCE ==========\n")

    for target in TARGETS:

        model_path = MODEL_DIR / f"{target.lower()}_model.joblib"
        model = joblib.load(model_path)

        importance_df = pd.DataFrame({
            "Feature": model.feature_names_in_,
            "Importance": model.feature_importances_
        })

        importance_df = importance_df.sort_values(
            "Importance",
            ascending=False
        )

        importance_df["Failure Type"] = target

        all_importance.append(importance_df)

        print(f"\n========== {target} ==========")
        print(
            importance_df[
                ["Feature", "Importance"]
            ].round(4).to_string(index=False)
        )

    final_df = pd.concat(
        all_importance,
        ignore_index=True
    )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    final_df.to_csv(
        REPORT_DIR / "diagnostic_feature_importance.csv",
        index=False
    )

    print("\n[INFO] Feature importance report saved.")
    print(
        REPORT_DIR / "diagnostic_feature_importance.csv"
    )


if __name__ == "__main__":
    main()

