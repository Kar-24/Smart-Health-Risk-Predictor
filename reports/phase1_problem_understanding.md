# Phase 1 — Problem Understanding

## Title
**Smart Health Risk Prediction & Recommendation System**

## Problem statement
Healthcare providers, insurers, and corporate wellness programmes routinely need
to triage individuals into actionable risk bands so that limited clinical and
coaching resources can be directed where they will have the most impact.
The challenge is that risk is multi-factorial: it emerges from a combination of
demographic, vital, lifestyle, and medical-history signals that no single
threshold can capture.

This project builds a **Machine-Learning-driven health risk classifier** that
takes a person's lifestyle and clinical inputs and predicts whether they are at
**Low**, **Medium**, or **High** risk. On top of the prediction, the system
emits **personalised recommendations** spanning diet, exercise, sleep, and
habit changes, so the output is not just a label but a starting point for
behaviour change.

## Why this problem matters
- **Chronic disease burden.** Cardiometabolic disease accounts for the
  majority of preventable deaths worldwide; identifying at-risk patients
  early enables low-cost interventions instead of expensive late-stage care.
- **Scarce clinician time.** Triage models let physicians and coaches focus
  attention on the subset of patients who will benefit most from a deeper
  consultation.
- **Personalisation at scale.** A rule-based clinical heuristic gives the
  same advice to everyone in a band. A model + recommendation layer lets us
  tailor suggestions to the specific inputs that drove the prediction.

## Who will use the system
| User                  | How they use it                                                    |
| --------------------- | ------------------------------------------------------------------ |
| Primary-care clinics  | Quick pre-visit triage to flag patients who need a deeper review.  |
| Corporate wellness    | Annual screening dashboards that route employees to the right programme. |
| Insurance underwriting | Lifestyle risk overlay alongside conventional actuarial factors.   |
| Individual users      | Self-service web app for awareness and lifestyle nudges.           |

## Expected impact
- **Earlier intervention** for high-risk patients via objective, repeatable triage.
- **Lower coaching cost** by focusing personalised programmes on medium/high bands.
- **Behaviour-change support** through targeted, threshold-driven recommendations
  rather than generic advice.
- **Auditability** — the trained classifier and the engineered risk-score rules
  are inspectable, so clinicians can sanity-check why a label was assigned.

## Dataset
- File: `data/health_activity_data.csv`
- 1,000 records × 16 columns covering demographics (age, gender, height, weight,
  BMI), vitals (heart rate, blood pressure), lifestyle (steps, calories, sleep,
  exercise, smoking, alcohol), and medical history (diabetes, heart disease).
- No native risk label — a clinical heuristic (Phase 2) synthesises a
  `Risk_Level` target from medically accepted thresholds so a supervised model
  can be trained.

## Project architecture

```
                    +------------------------------+
                    |  Raw CSV (health_activity)   |
                    +---------------+--------------+
                                    |
                                    v
              +------------------------------------------+
              |  Phase 2 — Preprocessing pipeline        |
              |  - clean nulls / duplicates              |
              |  - split Blood_Pressure -> Sys/Dia       |
              |  - clinical heuristic -> Risk_Level      |
              |  - encode categoricals                   |
              |  - cap outliers (IQR)                    |
              |  - StandardScaler                        |
              +---------------+--------------------------+
                              |
                +-------------+--------------+
                |                            |
                v                            v
   +-------------------------+   +--------------------------+
   |  Phase 3 — EDA (12      |   |  Phase 4 — Model build   |
   |  visualisations,        |   |  LogReg / RF / SVM       |
   |  insights report)       |   |  GridSearch + 5-fold CV  |
   +-------------------------+   +-------------+------------+
                                              |
                                              v
                              +-------------------------------+
                              |  Phase 5 — Evaluation         |
                              |  Acc / Prec / Recall / F1 /   |
                              |  ROC-AUC, confusion matrix,   |
                              |  per-class ROC, feature imp.  |
                              +---------------+---------------+
                                              |
                                              v
                              +-------------------------------+
                              |  best_model.pkl + scaler.pkl  |
                              |  + label_encoders.pkl         |
                              +---------------+---------------+
                                              |
                                              v
                +-----------------------------+------------------------+
                |  Phase 7 — Streamlit dashboard (app.py)              |
                |  - sidebar input form                                |
                |  - predict button -> HealthRiskPredictor             |
                |  - gauge + probability chart + class label           |
                |  - Phase 6 recommendation engine output              |
                |  - dataset explorer + model-insight tabs             |
                +-------------------------------------------------------+
```

## Deliverables for this phase
- `reports/phase1_problem_understanding.md` (this document)
- Architecture diagram embedded above
- Explanation of why this problem matters, who will use it, and the expected impact
