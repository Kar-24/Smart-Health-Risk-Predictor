# Phase 2 — Data Collection & Cleaning

Notebook: `notebooks/01_data_preprocessing.ipynb`

## Source dataset
- File: `data/health_activity_data.csv`
- Shape: **1,000 rows × 16 columns**
- Columns: `ID, Age, Gender, Height_cm, Weight_kg, BMI, Daily_Steps,
  Calories_Intake, Hours_of_Sleep, Heart_Rate, Blood_Pressure,
  Exercise_Hours_per_Week, Smoker, Alcohol_Consumption_per_Week,
  Diabetic, Heart_Disease`

## Steps performed

### 1. Null & duplicate handling
- The raw dataset contained **0 nulls** and **0 duplicates** on inspection
  (kept defensive `fillna` for the median/mode so the pipeline tolerates
  future data drift).
- Dropped the `ID` column — it has no predictive value.

### 2. Blood pressure split
- `Blood_Pressure` was a string like `137/72`.
- Split into two numeric columns, `Systolic_BP` and `Diastolic_BP`, so each
  is independently usable as a model feature.

### 3. Risk-label engineering
The dataset has no native risk label. A **clinical heuristic** assigns each
row a `Risk_Score`, then bins it into `Risk_Level ∈ {Low, Medium, High}`:

| Signal                              | Threshold                                   | Points |
| ----------------------------------- | ------------------------------------------- | ------ |
| BMI                                 | ≥30 or <18.5                                | +2     |
| BMI                                 | 25–30                                       | +1     |
| Blood pressure                      | Sys ≥140 or Dia ≥90                         | +2     |
| Blood pressure                      | Sys ≥130 or Dia ≥80                         | +1     |
| Heart rate                          | ≥100 or <60                                 | +1     |
| Daily steps                         | <5,000                                      | +1     |
| Exercise (hrs/week)                 | <2                                          | +1     |
| Sleep (hrs)                         | <6 or >9                                    | +1     |
| Smoker                              | Yes                                         | +2     |
| Alcohol per week                    | ≥7                                          | +1     |
| Diabetic                            | Yes                                         | +2     |
| Heart disease                       | Yes                                         | +3     |
| Age                                 | ≥60                                         | +1     |

Bins: `Low ≤3`, `Medium 4–6`, `High ≥7`.

Resulting distribution:
- Low: **355** (35.5%)
- Medium: **514** (51.4%)
- High: **131** (13.1%)

### 4. Categorical encoding
LabelEncoder on `Gender`, `Smoker`, `Diabetic`, `Heart_Disease`, plus a
dedicated encoder on `Risk_Level` (the target). Encoders are persisted to
`models/label_encoders.pkl` so prediction at inference time uses identical
mappings.

### 5. Outlier handling
IQR-based clipping (1.5 × IQR) on all continuous features. The dataset is
synthetic and well-bounded, so no records were materially clipped — the step
is wired in to harden the pipeline against future real data.

### 6. Scaling
`StandardScaler` fit on the continuous features only. Persisted to
`models/scaler.pkl` for inference.

## Artefacts produced
| Path                                | Purpose                                        |
| ----------------------------------- | ---------------------------------------------- |
| `data/cleaned_health_data.csv`      | Cleaned, encoded, unscaled — used for EDA      |
| `data/scaled_health_data.csv`       | Cleaned + scaled — used for model training     |
| `models/scaler.pkl`                 | Fitted `StandardScaler`                        |
| `models/label_encoders.pkl`         | `LabelEncoder` per categorical column          |
| `models/feature_columns.pkl`        | Ordered feature list used by the model         |
