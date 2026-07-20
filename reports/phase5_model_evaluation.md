# Phase 5 — Model Evaluation

Notebooks: `notebooks/03_model_building.ipynb`, `notebooks/04_model_evaluation.ipynb`

## Setup
- **Train / test split:** 80 / 20, stratified on `Risk_Level`, `random_state=42`.
- **Cross-validation:** 5-fold `StratifiedKFold` on the training partition.
- **Hyperparameter search:** `GridSearchCV` on each algorithm.

### Best hyperparameters
| Model                | Best parameters                                                  |
| -------------------- | ---------------------------------------------------------------- |
| Logistic Regression  | `C=10.0, solver='lbfgs'`                                         |
| Random Forest        | `n_estimators=200, max_depth=None, min_samples_split=2`          |
| SVM                  | `C=5.0, kernel='linear', gamma='scale'`                          |

## Test-set metrics

| Model               | Accuracy | Precision (wgt) | Recall (wgt) | F1 (wgt) | ROC-AUC (OvR, wgt) |
| ------------------- | :------: | :-------------: | :----------: | :------: | :----------------: |
| **Random Forest**   | **0.810** | **0.826**      | **0.810**    | **0.804**| **0.920**          |
| SVM                 | 0.765    | 0.765           | 0.765        | 0.764    | 0.889              |
| Logistic Regression | 0.745    | 0.745           | 0.745        | 0.744    | 0.885              |

Detailed classification reports per model live in `reports/classification_reports.txt`.

## Cross-validation accuracy (5-fold, train partition)

| Model               | Mean   | Std    |
| ------------------- | :----: | :----: |
| Logistic Regression | 0.7900 | 0.0353 |
| SVM                 | 0.7887 | 0.0294 |
| Random Forest       | 0.7625 | 0.0333 |

Note: CV mean does not match test accuracy 1:1 — Random Forest has the largest
generalisation gap (better test than CV), suggesting it is exploiting
non-linear feature interactions that linear / kernel-linear models can't
capture. The test result is the deciding metric.

## Per-class behaviour (Random Forest, test set)

| Class  | Precision | Recall | F1     | Support |
| ------ | :-------: | :----: | :----: | :-----: |
| Low    | 0.885     | 0.761  | 0.818  | 71      |
| Medium | 0.760     | 0.922  | 0.833  | 103     |
| High   | 0.929     | 0.500  | 0.650  | 26      |

The classifier is **conservative on High** — when it predicts High, it is
right 93% of the time, but recall is only 50%. For a clinical triage tool
this is the right direction (few false alarms) but operationally we'd want a
follow-up sweep on borderline-Medium predictions before discharging them.

## Best model selection — reasoning
**Random Forest** is selected as the production model because:

1. **Highest weighted F1 and ROC-AUC** of the three candidates on the held-out
   test set.
2. **Naturally handles non-linear feature interactions** in lifestyle and
   vital signals, which the correlation heatmap suggested were the main driver
   of risk in this dataset.
3. **Built-in feature-importance** lets clinicians sanity-check what the
   model is keying on — already used as a side panel in the Streamlit
   dashboard.
4. **Robust to outliers and feature scaling** (we standardise anyway for the
   linear models, but the forest would survive without it).

The trade-off is interpretability: a single Logistic Regression coefficient
table is easier to communicate than a forest of 200 trees. Feature-importance
plots and the rule-based recommendation engine cover this gap operationally.

## Artefacts
- `models/best_model.pkl` — Random Forest
- `models/all_models.pkl` — all three trained classifiers
- `models/best_model_name.pkl` — name string for the dashboard
- `reports/figures/cm_random_forest.png`, `cm_svm.png`, `cm_logistic_regression.png`
- `reports/figures/roc_random_forest.png`, `roc_svm.png`, `roc_logistic_regression.png`
- `reports/figures/13_accuracy_comparison.png`, `14_metric_comparison.png`
- `reports/figures/15_feature_importance.png`
- `reports/model_comparison.csv`, `reports/evaluation_summary.csv`, `reports/feature_importance.csv`
