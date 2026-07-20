# Smart Health Risk Prediction & Recommendation System

End-to-end machine learning project that predicts a person's overall health
risk (`Low`, `Medium`, or `High`) from lifestyle and clinical inputs, then
returns personalized diet, exercise, sleep, and habit recommendations through a
Streamlit dashboard.

> Machine Learning Internship Final Assignment.

## Highlights

- **Dataset:** 1,000 patient records with demographics, vitals, lifestyle, and
  medical-history features.
- **Risk label:** generated from a transparent clinical heuristic using BMI,
  blood pressure, activity, sleep, smoking, alcohol intake, diabetes, and heart
  disease history.
- **Models:** Logistic Regression, Random Forest, and SVM.
- **Best local artifact:** Random Forest, regenerated for the pinned local
  environment in `requirements.txt`.
- **Recommendation engine:** rule-driven, so advice responds directly to the
  user's inputs instead of only the model class.
- **Dashboard:** Streamlit app with Prediction, Dataset, and Model insights
  tabs.

## Project Structure

```text
.
|-- app/
|   |-- __init__.py
|   |-- predict.py
|   `-- recommendation_engine.py
|-- data/
|   |-- health_activity_data.csv
|   |-- cleaned_health_data.csv
|   `-- scaled_health_data.csv
|-- models/
|   |-- all_models.pkl
|   |-- best_model.pkl
|   |-- best_model_name.pkl
|   |-- feature_columns.pkl
|   |-- label_encoders.pkl
|   `-- scaler.pkl
|-- notebooks/
|   |-- 01_data_preprocessing.ipynb
|   |-- 02_eda.ipynb
|   |-- 03_model_building.ipynb
|   `-- 04_model_evaluation.ipynb
|-- reports/
|   |-- figures/
|   |-- classification_reports.txt
|   |-- evaluation_summary.csv
|   |-- feature_importance.csv
|   `-- model_comparison.csv
|-- scripts/
|   `-- regenerate_artifacts.py
|-- app.py
|-- README.md
`-- requirements.txt
```

## Quick Start

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the dashboard:

```bash
streamlit run app.py
```

Then open the local Streamlit URL, fill in the sidebar inputs, and click
`Predict risk`.

## Regenerate Model Artifacts

The app loads saved `.pkl` files from `models/`. Pickle files are sensitive to
the Python, `scikit-learn`, and `joblib` versions used to create them. If the
app fails while loading `best_model.pkl`, regenerate the artifacts in the same
environment used to run Streamlit:

```bash
python scripts/regenerate_artifacts.py
```

This script rebuilds:

- `data/cleaned_health_data.csv`
- `data/scaled_health_data.csv`
- `models/scaler.pkl`
- `models/label_encoders.pkl`
- `models/feature_columns.pkl`
- `models/best_model.pkl`
- `models/all_models.pkl`
- `models/best_model_name.pkl`
- `reports/model_comparison.csv`

After it finishes, restart Streamlit:

```bash
streamlit run app.py
```

## Full Notebook Pipeline

To rerun the original notebook workflow:

```bash
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_preprocessing.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/02_eda.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/03_model_building.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/04_model_evaluation.ipynb
```

Use the same Python environment for the notebooks and Streamlit so the saved
model artifacts remain loadable.

## Troubleshooting

### `KeyError: 0` while loading `best_model.pkl`

This usually means the `.pkl` files were created with different
`scikit-learn` or `joblib` versions than the ones currently running the app.

Check your versions:

```bash
python -c "import sklearn, joblib; print(sklearn.__version__, joblib.__version__)"
```

Then regenerate the artifacts:

```bash
python scripts/regenerate_artifacts.py
```

### `NameError: name '__file__' is not defined` in notebooks

`__file__` exists when Python runs a `.py` script, but not always inside
notebooks. Run notebooks from the project root or use the existing notebook
path fallback logic.

## Pipeline Summary

| Phase | Description | File |
| --- | --- | --- |
| 1 | Problem framing and architecture | `reports/phase1_problem_understanding.md` |
| 2 | Cleaning, encoding, risk-label engineering, scaling | `notebooks/01_data_preprocessing.ipynb` |
| 3 | Exploratory data analysis | `notebooks/02_eda.ipynb` |
| 4 | Model training | `notebooks/03_model_building.ipynb` |
| 5 | Model evaluation | `notebooks/04_model_evaluation.ipynb` |
| 6 | Recommendation logic | `app/recommendation_engine.py` |
| 7 | Streamlit dashboard | `app.py` |

## Notes

- Dependency versions for `scikit-learn` and `joblib` are pinned in
  `requirements.txt` because the app loads persisted pickle artifacts.
- The clinical heuristic used to create `Risk_Level` is documented in
  `reports/phase2_data_preprocessing.md`.
