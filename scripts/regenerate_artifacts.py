"""Regenerate preprocessing and model artifacts for the local Python env."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

CONTINUOUS_COLUMNS = [
    "Age",
    "Height_cm",
    "Weight_kg",
    "BMI",
    "Daily_Steps",
    "Calories_Intake",
    "Hours_of_Sleep",
    "Heart_Rate",
    "Exercise_Hours_per_Week",
    "Alcohol_Consumption_per_Week",
    "Systolic_BP",
    "Diastolic_BP",
]
CATEGORICAL_COLUMNS = ["Gender", "Smoker", "Diabetic", "Heart_Disease"]
FEATURE_COLUMNS = CONTINUOUS_COLUMNS + CATEGORICAL_COLUMNS


def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates().reset_index(drop=True)
    if "ID" in df.columns:
        df = df.drop(columns=["ID"])

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

    categorical_cols = df.select_dtypes(include=["object"]).columns
    for col in categorical_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    return df


def split_blood_pressure(df: pd.DataFrame) -> pd.DataFrame:
    bp = df["Blood_Pressure"].astype(str).str.split("/", expand=True)
    df["Systolic_BP"] = pd.to_numeric(bp[0], errors="coerce")
    df["Diastolic_BP"] = pd.to_numeric(bp[1], errors="coerce")
    df = df.drop(columns=["Blood_Pressure"])
    df["Systolic_BP"] = df["Systolic_BP"].fillna(df["Systolic_BP"].median())
    df["Diastolic_BP"] = df["Diastolic_BP"].fillna(df["Diastolic_BP"].median())
    return df


def compute_risk_score(row: pd.Series) -> int:
    score = 0

    if row["BMI"] >= 30 or row["BMI"] < 18.5:
        score += 2
    elif row["BMI"] >= 25:
        score += 1

    if row["Systolic_BP"] >= 140 or row["Diastolic_BP"] >= 90:
        score += 2
    elif row["Systolic_BP"] >= 130 or row["Diastolic_BP"] >= 80:
        score += 1

    if row["Heart_Rate"] >= 100 or row["Heart_Rate"] < 60:
        score += 1
    if row["Daily_Steps"] < 5000:
        score += 1
    if row["Exercise_Hours_per_Week"] < 2:
        score += 1
    if row["Hours_of_Sleep"] < 6 or row["Hours_of_Sleep"] > 9:
        score += 1
    if str(row["Smoker"]).strip().lower() == "yes":
        score += 2
    if row["Alcohol_Consumption_per_Week"] >= 7:
        score += 1
    if str(row["Diabetic"]).strip().lower() == "yes":
        score += 2
    if str(row["Heart_Disease"]).strip().lower() == "yes":
        score += 3

    return score


def assign_risk_level(score: int) -> str:
    if score <= 3:
        return "Low"
    if score <= 6:
        return "Medium"
    return "High"


def engineer_target(df: pd.DataFrame) -> pd.DataFrame:
    df["Risk_Score"] = df.apply(compute_risk_score, axis=1)
    df["Risk_Level"] = df["Risk_Score"].apply(assign_risk_level)
    return df


def encode_categoricals(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, LabelEncoder]]:
    encoders = {}
    for col in CATEGORICAL_COLUMNS:
        encoder = LabelEncoder()
        df[col] = encoder.fit_transform(df[col].astype(str))
        encoders[col] = encoder

    target_encoder = LabelEncoder()
    target_encoder.fit(["Low", "Medium", "High"])
    df["Risk_Level_Encoded"] = target_encoder.transform(df["Risk_Level"])
    encoders["Risk_Level"] = target_encoder
    return df, encoders


def cap_outliers(df: pd.DataFrame) -> pd.DataFrame:
    for col in CONTINUOUS_COLUMNS:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        df[col] = df[col].clip(lower=q1 - 1.5 * iqr, upper=q3 + 1.5 * iqr)
    return df


def preprocess() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "health_activity_data.csv")
    df = basic_clean(df)
    df = split_blood_pressure(df)
    df = engineer_target(df)
    df, encoders = encode_categoricals(df)
    df = cap_outliers(df)

    df.to_csv(DATA_DIR / "cleaned_health_data.csv", index=False)

    scaled_df = df.copy()
    scaler = StandardScaler()
    scaled_df[CONTINUOUS_COLUMNS] = scaler.fit_transform(scaled_df[CONTINUOUS_COLUMNS])
    scaled_df.to_csv(DATA_DIR / "scaled_health_data.csv", index=False)

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(scaler, MODELS_DIR / "scaler.pkl")
    joblib.dump(encoders, MODELS_DIR / "label_encoders.pkl")
    joblib.dump(FEATURE_COLUMNS, MODELS_DIR / "feature_columns.pkl")

    return scaled_df


def train_models(df: pd.DataFrame) -> pd.DataFrame:
    X = df[FEATURE_COLUMNS].values
    y = df["Risk_Level_Encoded"].values
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, multi_class="multinomial", C=1.0),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            min_samples_split=2,
            random_state=42,
            n_jobs=1,
        ),
        "SVM": SVC(C=1.0, kernel="rbf", gamma="scale", probability=True, random_state=42),
    }
    for model in models.values():
        model.fit(X_train, y_train)

    rows = []
    for name, model in models.items():
        y_pred = model.predict(X_test)
        rows.append(
            {
                "Model": name,
                "Test_Accuracy": accuracy_score(y_test, y_pred),
                "Precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
                "Recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
                "F1": f1_score(y_test, y_pred, average="weighted", zero_division=0),
            }
        )

    comparison = pd.DataFrame(rows).sort_values("Test_Accuracy", ascending=False).reset_index(drop=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    comparison.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)

    best_name = str(comparison.iloc[0]["Model"])
    joblib.dump(models[best_name], MODELS_DIR / "best_model.pkl")
    joblib.dump(models, MODELS_DIR / "all_models.pkl")
    joblib.dump(best_name, MODELS_DIR / "best_model_name.pkl")

    return comparison


def main() -> None:
    scaled_df = preprocess()
    comparison = train_models(scaled_df)
    print(comparison.round(4).to_string(index=False))
    print(f"Saved compatible artifacts to {MODELS_DIR}")


if __name__ == "__main__":
    main()
