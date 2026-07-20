# Phase 3 — Exploratory Data Analysis (EDA)

Notebook: `notebooks/02_eda.ipynb`
Figures: `reports/figures/`

## Visualisations produced (12)

| # | File                              | Purpose                                                      |
| - | --------------------------------- | ------------------------------------------------------------ |
| 1 | `01_risk_distribution.png`        | Count of each Risk_Level                                     |
| 2 | `02_correlation_heatmap.png`      | Pearson correlation across all numeric features              |
| 3 | `03_age_vs_risk.png`              | Stacked histogram of age by risk band                        |
| 4 | `04_bmi_by_risk.png`              | BMI boxplot per risk, with WHO BMI threshold lines           |
| 5 | `05_daily_steps_by_risk.png`      | Violin plot — activity volume vs risk                        |
| 6 | `06_exercise_by_risk.png`         | Weekly exercise hours per risk band                          |
| 7 | `07_sleep_density.png`            | KDE of sleep hours overlaid by risk                          |
| 8 | `08_blood_pressure.png`           | Scatter of Systolic vs Diastolic, coloured by risk           |
| 9 | `09_smoker_vs_risk.png`           | Stacked-proportion bars — smoker status vs risk              |
| 10 | `10_conditions_by_risk.png`      | Prevalence of diabetes & heart disease per risk band         |
| 11 | `11_gender_vs_risk.png`          | Gender × risk count plot                                     |
| 12 | `12_lifestyle_pairplot.png`      | Pairwise lifestyle feature view, coloured by risk            |

## Key insights

### 1. Class balance is moderate, not severe
Medium (51.4%) dominates, Low (35.5%) is healthy, and High (13.1%) is the
rare class. This is consistent with how risk bands typically distribute in
a general population and motivates **`stratify=y`** during the train/test
split plus **macro-averaged metrics** in evaluation.

### 2. Lifestyle signals dominate clinical history in this dataset
The correlation heatmap shows weak pairwise correlations among continuous
features (no |r| > 0.05). The risk label is therefore driven by *combinations*
of features rather than any single dominant predictor — which is why a
non-linear model (Random Forest) ends up outperforming Logistic Regression on
the test set.

### 3. BMI separates classes more cleanly than any vital
The BMI boxplot shows the High band shifted clearly above the WHO obesity
line (≥30), with Medium straddling overweight (25–30) and Low concentrated
in normal range. BMI ends up as a top-3 feature in the Random Forest
importance ranking.

### 4. Activity and sleep are protective, not corrective
The High band has visibly lower median steps and exercise hours, and a
wider sleep distribution skewed toward <6 h or >9 h. Both ends of the sleep
range are over-represented in High — which justifies the bidirectional
sleep rule in the recommendation engine.

### 5. Smoking and pre-existing conditions are the strongest categorical lifts
Smokers and diabetics are over-represented in Medium and High; the prevalence
chart shows a near-vertical jump for both diabetes and heart disease going
from Low → High. The recommendation engine therefore surfaces these as the
highest-priority habit changes when present.

### 6. Age is a coarse but real lift
Risk shifts upward with age, but the overlap is large — age alone is a poor
classifier and only contributes meaningfully when combined with vitals
(BP) and lifestyle (low activity). The pairplot makes the joint structure
visible.

## Deliverables checklist
- [x] Correlation heatmap
- [x] Risk distribution chart
- [x] Age vs disease graph
- [x] BMI analysis
- [x] Lifestyle comparison charts
- [x] ≥10 visualisations (delivered 12)
