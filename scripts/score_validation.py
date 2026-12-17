from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS_CSV = PROJECT_ROOT / "results" / "ocr_validation_predictions.csv"
REVIEWS_CSV = PROJECT_ROOT / "results" / "ocr_validation_review.csv"


def failure_stage(row: pd.Series) -> str:
    if row["status"] == "NO_DISPLAY":
        return "detection"

    digit_count = int(row["digit_count"])
    actual_digit_count = sum(character.isdigit() for character in row["actual_reading"])

    if row["status"] == "OCR_FAILED":
        if digit_count == 0:
            return "segmentation"
        return "decoding"

    if digit_count != actual_digit_count:
        return "segmentation"

    if row["prediction"] != row["actual_reading"]:
        return "wrong_digit"

    return "correct"


def exact_match_rate(df: pd.DataFrame) -> float:
    return df["prediction"].eq(df["actual_reading"]).mean() * 100


def main() -> None:
    if not PREDICTIONS_CSV.exists():
        raise FileNotFoundError(
            f"Missing predictions file: {PREDICTIONS_CSV}"
        )
    if not REVIEWS_CSV.exists():
        raise FileNotFoundError(
            f"Missing review file: {REVIEWS_CSV}"
        )

    predictions = pd.read_csv(PREDICTIONS_CSV, dtype=str).fillna("")
    reviews = pd.read_csv(REVIEWS_CSV, dtype=str).fillna("")

    prediction_columns = {
        "image",
        "status",
        "prediction",
        "digit_count",
    }
    missing_prediction_columns = prediction_columns.difference(predictions.columns)
    if missing_prediction_columns:
        raise ValueError(
            "Predictions CSV is missing columns: "
            + ", ".join(sorted(missing_prediction_columns))
        )

    review_columns = {"image", "actual_reading"}
    missing_review_columns = review_columns.difference(reviews.columns)
    if missing_review_columns:
        raise ValueError(
            "Review CSV is missing columns: "
            + ", ".join(sorted(missing_review_columns))
        )

    df = predictions.merge(
        reviews[["image", "actual_reading"]],
        on="image",
        how="left",
    )
    if df["actual_reading"].isna().any():
        raise ValueError("One or more predictions have no ground-truth reading")

    df["failure_stage"] = df.apply(failure_stage, axis=1)

    print(df.head())
    print("Rows:", len(df))
    print("Failure stages:")
    print(df["failure_stage"].value_counts())

    print(f"Exact match: {exact_match_rate(df):.2f}%")


if __name__ == "__main__":
    main()
