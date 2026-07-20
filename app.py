"""
Smart Health Risk Prediction & Recommendation System
Phase 7 - Streamlit dashboard.

Run with:  streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.predict import HealthRiskPredictor
from app.recommendation_engine import HealthInputs, generate_recommendations

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "reports" / "figures"

RISK_COLORS = {"Low": "#4CAF50", "Medium": "#FFC107", "High": "#F44336"}

st.set_page_config(
    page_title="Smart Health Risk Predictor",
    page_icon=":heart:",
    layout="wide",
)


@st.cache_resource
def get_predictor() -> HealthRiskPredictor:
    return HealthRiskPredictor()


@st.cache_data
def load_dataset() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "cleaned_health_data.csv")


def render_header():
    st.title("Smart Health Risk Prediction & Recommendation System")
    st.caption(
        "Predicts a person's overall health-risk band (Low / Medium / High) from "
        "lifestyle and clinical inputs, then returns personalised recommendations."
    )


def sidebar_inputs() -> dict:
    st.sidebar.header("Patient inputs")

    with st.sidebar.expander("Demographics", expanded=True):
        age = st.slider("Age", 18, 90, 35)
        gender = st.radio("Gender", ["Male", "Female"], horizontal=True)
        height_cm = st.number_input("Height (cm)", 140, 220, 170)
        weight_kg = st.number_input("Weight (kg)", 35, 200, 70)

    with st.sidebar.expander("Vitals", expanded=True):
        heart_rate = st.slider("Resting heart rate (bpm)", 40, 140, 75)
        systolic_bp = st.slider("Systolic BP (mmHg)", 80, 200, 120)
        diastolic_bp = st.slider("Diastolic BP (mmHg)", 50, 130, 80)

    with st.sidebar.expander("Lifestyle", expanded=True):
        daily_steps = st.slider("Daily steps", 0, 25000, 8000, step=500)
        calories_intake = st.slider("Calories intake (kcal/day)", 1000, 4500, 2200, step=50)
        hours_of_sleep = st.slider("Sleep (hours/night)", 3.0, 11.0, 7.0, step=0.1)
        exercise_hours_per_week = st.slider("Exercise (hours/week)", 0.0, 20.0, 3.0, step=0.5)
        smoker = st.radio("Smoker", ["No", "Yes"], horizontal=True)
        alcohol_per_week = st.slider("Alcoholic drinks per week", 0, 30, 2)

    with st.sidebar.expander("Medical history", expanded=True):
        diabetic = st.radio("Diabetic", ["No", "Yes"], horizontal=True)
        heart_disease = st.radio("Heart disease", ["No", "Yes"], horizontal=True)

    bmi = round(weight_kg / ((height_cm / 100) ** 2), 2)
    st.sidebar.metric("Computed BMI", bmi)

    return {
        "age": age, "gender": gender,
        "height_cm": height_cm, "weight_kg": weight_kg, "bmi": bmi,
        "daily_steps": daily_steps, "calories_intake": calories_intake,
        "hours_of_sleep": hours_of_sleep, "heart_rate": heart_rate,
        "systolic_bp": systolic_bp, "diastolic_bp": diastolic_bp,
        "exercise_hours_per_week": exercise_hours_per_week,
        "smoker": smoker, "alcohol_per_week": alcohol_per_week,
        "diabetic": diabetic, "heart_disease": heart_disease,
    }


def risk_gauge(probabilities: dict[str, float]) -> go.Figure:
    score = probabilities.get("Low", 0) * 25 + probabilities.get("Medium", 0) * 60 + probabilities.get("High", 0) * 90
    return go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        title={"text": "Risk score (composite)"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#1f2933"},
            "steps": [
                {"range": [0, 40], "color": "#C8E6C9"},
                {"range": [40, 70], "color": "#FFE082"},
                {"range": [70, 100], "color": "#FFCDD2"},
            ],
        },
    )).update_layout(height=280, margin=dict(l=10, r=10, t=40, b=10))


def render_prediction(result: dict):
    risk = result["risk_level"]
    color = RISK_COLORS.get(risk, "#607D8B")
    st.markdown(
        f"<div style='background:{color};padding:18px;border-radius:8px;color:white;text-align:center;"
        f"font-size:22px;font-weight:600;'>Predicted Risk Level: {risk}</div>",
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns([1, 1])
    with c1:
        st.plotly_chart(risk_gauge(result["probabilities"]), use_container_width=True)
    with c2:
        prob_df = pd.DataFrame({
            "Risk": result["class_names"],
            "Probability": [result["probabilities"][c] for c in result["class_names"]],
        })
        fig = px.bar(prob_df, x="Risk", y="Probability", color="Risk",
                     color_discrete_map=RISK_COLORS, text="Probability")
        fig.update_traces(texttemplate="%{y:.2%}", textposition="outside")
        fig.update_layout(yaxis_tickformat=".0%", yaxis_range=[0, 1.05],
                          showlegend=False, height=280, margin=dict(l=10, r=10, t=40, b=10),
                          title="Class probabilities")
        st.plotly_chart(fig, use_container_width=True)

    st.caption(f"Model used: **{result['model_used']}**")


def render_recommendations(recs: dict):
    st.markdown(f"#### {recs['headline']}")
    cols = st.columns(2)
    with cols[0]:
        st.markdown("##### Diet")
        for tip in recs["diet"]:
            st.markdown(f"- {tip}")
        st.markdown("##### Sleep")
        for tip in recs["sleep"]:
            st.markdown(f"- {tip}")
    with cols[1]:
        st.markdown("##### Exercise")
        for tip in recs["exercise"]:
            st.markdown(f"- {tip}")
        st.markdown("##### Stress & habits")
        for tip in recs["stress_habits"]:
            st.markdown(f"- {tip}")


def render_dataset_explorer():
    df = load_dataset()
    st.write(f"Dataset: **{df.shape[0]} patients × {df.shape[1]} features**")
    risk_counts = df["Risk_Level"].value_counts().reindex(["Low", "Medium", "High"]).reset_index()
    risk_counts.columns = ["Risk_Level", "Count"]
    fig = px.bar(risk_counts, x="Risk_Level", y="Count", color="Risk_Level",
                 color_discrete_map=RISK_COLORS, text="Count",
                 title="Risk-level distribution in training data")
    st.plotly_chart(fig, use_container_width=True)

    show_cols = st.multiselect(
        "Columns",
        options=list(df.columns),
        default=["Age", "Gender", "BMI", "Daily_Steps", "Hours_of_Sleep", "Risk_Level"],
    )
    st.dataframe(df[show_cols].head(50), use_container_width=True)


def render_model_insights():
    summary_path = ROOT / "reports" / "evaluation_summary.csv"
    if summary_path.exists():
        st.markdown("##### Model comparison (test set)")
        st.dataframe(pd.read_csv(summary_path).round(4), use_container_width=True)

    cols = st.columns(2)
    cm_path = FIG_DIR / "cm_random_forest.png"
    roc_path = FIG_DIR / "roc_random_forest.png"
    fi_path = FIG_DIR / "15_feature_importance.png"
    if cm_path.exists():
        cols[0].image(str(cm_path), caption="Confusion matrix — Random Forest")
    if roc_path.exists():
        cols[1].image(str(roc_path), caption="ROC curves — Random Forest")
    if fi_path.exists():
        st.image(str(fi_path), caption="Feature importance — Random Forest")


def main():
    render_header()
    payload = sidebar_inputs()
    predict_clicked = st.sidebar.button("Predict risk", type="primary", use_container_width=True)

    tab_predict, tab_data, tab_models = st.tabs(["Prediction", "Dataset", "Model insights"])

    with tab_predict:
        if predict_clicked:
            predictor = get_predictor()
            result = predictor.predict(payload)
            render_prediction(result)

            inputs_obj = HealthInputs(**payload)
            recs = generate_recommendations(inputs_obj, result["risk_level"])
            st.markdown("---")
            st.subheader("Personalised recommendations")
            render_recommendations(recs)
        else:
            st.info("Fill the sidebar inputs and click **Predict risk** to see the result.")

    with tab_data:
        render_dataset_explorer()

    with tab_models:
        render_model_insights()


if __name__ == "__main__":
    main()
