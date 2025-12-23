import pandas as pd
from sklearn.preprocessing import StandardScaler
from pathlib import Path
import argparse


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

    df = df.drop_duplicates()
    df = df.drop(columns=["customerID"])

    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    categorical_cols = df.select_dtypes(include=["object"]).columns
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

    bool_cols = df.select_dtypes(include="bool").columns
    df[bool_cols] = df[bool_cols].astype(int)

    return df


def scale_numeric_features(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    scaler = StandardScaler()
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
    return df


def run_pipeline(input_path: Path, output_path: Path) -> None:
    df_raw = pd.read_csv(input_path)
    df_clean = preprocess_data(df_raw)

    numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    df_final = scale_numeric_features(df_clean, numeric_cols)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_final.to_csv(output_path, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()
    run_pipeline(args.input, args.output)
