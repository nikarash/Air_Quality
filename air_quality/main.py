from src.data_loader import load_data
from src.preprocessing import basic_preprocessing

from src.missing_analysis import plot_missing_ratio

from src.imputation.baseline import linear_interpolation
from src.imputation.ml_imputer import (
    train_ml_imputer,
    impute_ml
)

from src.forecasting import run_forecasting_pipeline

from src.config import (
    RAW_DATA_PATH,
    TARGET_COL
)


def main():

    print("=" * 50)
    print("AIR QUALITY ML PIPELINE")
    print("=" * 50)

    # --------------------------------------------------
    # 1. Load Data
    # --------------------------------------------------

    print("\n[1] Loading data...")

    df = load_data(RAW_DATA_PATH)

    print(f"Dataset shape: {df.shape}")

    # --------------------------------------------------
    # 2. Preprocessing
    # --------------------------------------------------

    print("\n[2] Preprocessing data...")

    df = basic_preprocessing(df)

    print("Preprocessing completed")

    # --------------------------------------------------
    # 3. Missing Analysis
    # --------------------------------------------------

    print("\n[3] Missing value analysis...")

    plot_missing_ratio(df)

    # --------------------------------------------------
    # 4. Baseline Imputation
    # --------------------------------------------------

    df = linear_interpolation(
        df,
        TARGET_COL
    )

    remaining_missing = df[TARGET_COL].isna().sum()

    print(
        f"Remaining missing values in {TARGET_COL}: "
        f"{remaining_missing}"
    )

    # --------------------------------------------------
    # 5. ML Imputation
    # --------------------------------------------------

    # print("\n[5] ML-based imputation...")

    # ml_model = train_ml_imputer(
    #     df,
    #     TARGET_COL,
    #     model="rf"
    # )

    # df = impute_ml(
    #     df,
    #     ml_model,
    #     TARGET_COL
    # )

    # print("ML imputation completed")

    # --------------------------------------------------
    # 6. Forecasting
    # --------------------------------------------------

    print("\n[6] Forecasting next 24 hours...")

    forecast = run_forecasting_pipeline(
        df=df,
        target=TARGET_COL,
        lag=24,
        steps=24
    )

    print("\nForecast Results:\n")

    for hour, value in enumerate(
            forecast,
            start=1):

        print(
            f"Hour {hour:02d}: "
            f"{float(value):.2f}"
        )

    print("\nPipeline completed successfully")


if __name__ == "__main__":
    main()