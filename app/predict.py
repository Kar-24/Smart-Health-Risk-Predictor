"""
Prediction utility — loads the persisted model + scaler and produces a
risk-class prediction and class probabilities from raw user inputs.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"


def _load_artifact(filename: str):
    path = MODELS_DIR / filename
    try:
        return joblib.load(path)
    except (EOFError, ImportError, KeyError, ModuleNotFoundError, pickle.UnpicklingError, ValueError) as exc:
        raise RuntimeError(
            "Model artifacts could not be loaded. They are likely incompatible "
            "with this Python/scikit-learn/joblib environment. Run "
            "`python scripts/regenerate_artifacts.py` from the project root, "
            "then restart Streamlit."
        ) from exc


class HealthRiskPredictor:
    def __init__(self):
        self.model = _load_artifact("best_model.pkl")
        self.scaler = _load_artifact("scaler.pkl")
        self.encoders = _load_artifact("label_encoders.pkl")
        self.feature_cols = _load_artifact("feature_columns.pkl")
        self.best_model_name = _load_artifact("best_model_name.pkl")
        self.class_names = list(self.encoders["Risk_Level"].classes_)

    def _encode_input(self, payload: dict) -> pd.DataFrame:
        row = {
            "Age": payload["age"],
            "Height_cm": payload["height_cm"],
            "Weight_kg": payload["weight_kg"],
            "BMI": payload["bmi"],
            "Daily_Steps": payload["daily_steps"],
            "Calories_Intake": payload["calories_intake"],
            "Hours_of_Sleep": payload["hours_of_sleep"],
            "Heart_Rate": payload["heart_rate"],
            "Exercise_Hours_per_Week": payload["exercise_hours_per_week"],
            "Alcohol_Consumption_per_Week": payload["alcohol_per_week"],
            "Systolic_BP": payload["systolic_bp"],
            "Diastolic_BP": payload["diastolic_bp"],
            "Gender": self.encoders["Gender"].transform([payload["gender"]])[0],
            "Smoker": self.encoders["Smoker"].transform([payload["smoker"]])[0],
            "Diabetic": self.encoders["Diabetic"].transform([payload["diabetic"]])[0],
            "Heart_Disease": self.encoders["Heart_Disease"].transform([payload["heart_disease"]])[0],
        }
        df = pd.DataFrame([row])[self.feature_cols]

        continuous = [
            "Age", "Height_cm", "Weight_kg", "BMI", "Daily_Steps",
            "Calories_Intake", "Hours_of_Sleep", "Heart_Rate",
            "Exercise_Hours_per_Week", "Alcohol_Consumption_per_Week",
            "Systolic_BP", "Diastolic_BP",
        ]
        df[continuous] = self.scaler.transform(df[continuous])
        return df

    def predict(self, payload: dict) -> dict:
        X = self._encode_input(payload).values
        pred_idx = int(self.model.predict(X)[0])
        proba = self.model.predict_proba(X)[0]
        return {
            "risk_level": self.class_names[pred_idx],
            "class_names": self.class_names,
            "probabilities": {cls: float(p) for cls, p in zip(self.class_names, proba)},
            "model_used": self.best_model_name,
        }
