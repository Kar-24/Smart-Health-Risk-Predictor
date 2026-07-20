"""
Phase 6 - Recommendation Engine

Generates personalised lifestyle suggestions in four buckets:
diet, exercise, sleep, stress / habits. Each suggestion is triggered
by a specific clinical / lifestyle threshold rather than the model's
predicted class alone, so advice stays consistent with the inputs.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class HealthInputs:
    age: int
    gender: str
    height_cm: float
    weight_kg: float
    bmi: float
    daily_steps: int
    calories_intake: int
    hours_of_sleep: float
    heart_rate: int
    systolic_bp: int
    diastolic_bp: int
    exercise_hours_per_week: float
    smoker: str
    alcohol_per_week: int
    diabetic: str
    heart_disease: str


_HEADLINES = {
    "Low": "Healthy profile — keep up the current routine and re-check vitals every 6 months.",
    "Medium": "Borderline profile — a few targeted lifestyle changes can stop this drifting higher.",
    "High": "Elevated risk detected — schedule a consultation with a physician and act on the suggestions below.",
}


def _diet(inp: HealthInputs) -> list[str]:
    tips = []
    if inp.bmi >= 30:
        tips.append("BMI is in the obese range — aim for a 500 kcal/day deficit with a Mediterranean-style plate.")
    elif inp.bmi >= 25:
        tips.append("BMI is overweight — replace refined carbs with whole grains and add a serving of vegetables to every meal.")
    elif inp.bmi < 18.5:
        tips.append("BMI is underweight — add nutrient-dense calories (nuts, dairy, lean protein) across 4–5 small meals.")

    if inp.calories_intake > 2800:
        tips.append("Calorie intake is high — log meals for a week and trim portion sizes on the biggest meal of the day.")
    elif inp.calories_intake < 1500:
        tips.append("Calorie intake looks low — ensure adequate protein (>1 g/kg body weight) and complex carbs to avoid muscle loss.")

    if str(inp.diabetic).strip().lower() == "yes":
        tips.append("Diabetic: limit added sugar to <25 g/day, prioritise low-GI foods, and pair carbs with protein or fat.")
    if inp.systolic_bp >= 130 or inp.diastolic_bp >= 80:
        tips.append("Elevated blood pressure: target <2 g sodium/day (DASH diet), and increase potassium-rich foods like bananas and leafy greens.")

    if not tips:
        tips.append("Diet looks balanced — maintain a variety of whole foods and 5 servings of fruit/veg daily.")
    return tips


def _exercise(inp: HealthInputs) -> list[str]:
    tips = []
    if inp.daily_steps < 5000:
        tips.append(f"Daily steps ({inp.daily_steps}) are below the sedentary threshold — target 7,500+ with two 20-minute walks.")
    elif inp.daily_steps < 8000:
        tips.append(f"Daily steps ({inp.daily_steps}) are moderate — push toward 10,000 by adding a brisk evening walk.")

    if inp.exercise_hours_per_week < 2.5:
        tips.append("Weekly exercise is below WHO guidance — schedule 150 min of moderate cardio (e.g. 5×30 min) plus 2 strength sessions.")
    elif inp.exercise_hours_per_week < 5:
        tips.append("Add 1–2 resistance-training sessions per week to complement cardio and protect lean mass.")

    if str(inp.heart_disease).strip().lower() == "yes":
        tips.append("With a heart-disease history, keep workouts in zone 2 (60–70% HRmax) and clear high-intensity sessions with your cardiologist.")
    if inp.heart_rate >= 100:
        tips.append("Resting heart rate is high — build aerobic base with low-intensity steady-state cardio before adding intensity.")
    elif inp.heart_rate < 60 and inp.exercise_hours_per_week < 3:
        tips.append("Low resting HR with little exercise can indicate deconditioning — start with a light walking programme and a check-up.")

    if not tips:
        tips.append("Activity level looks good — keep the routine and rotate cardio, strength, and mobility work.")
    return tips


def _sleep(inp: HealthInputs) -> list[str]:
    tips = []
    if inp.hours_of_sleep < 6:
        tips.append(f"Sleep is short ({inp.hours_of_sleep} h) — aim for 7–8 h, fix a consistent bedtime, and avoid screens 30 min before sleep.")
    elif inp.hours_of_sleep > 9:
        tips.append(f"Sleeping {inp.hours_of_sleep} h regularly can signal poor sleep quality or underlying fatigue — track sleep efficiency for a week.")
    else:
        tips.append("Sleep duration is in the healthy 7–9 h range — preserve a regular wake time on weekends.")
    return tips


def _stress_and_habits(inp: HealthInputs) -> list[str]:
    tips = []
    if str(inp.smoker).strip().lower() == "yes":
        tips.append("Smoking is the single biggest modifiable risk factor here — explore NRT or a structured cessation programme.")
    if inp.alcohol_per_week >= 14:
        tips.append(f"Alcohol intake ({inp.alcohol_per_week} drinks/week) exceeds low-risk limits — aim for ≤7 with at least 3 alcohol-free days.")
    elif inp.alcohol_per_week >= 7:
        tips.append("Alcohol intake is moderate — keep weekly total under 7 and avoid daily drinking.")

    tips.append("Practice a 5-minute breathing or meditation routine daily to lower sympathetic tone.")
    return tips


def generate_recommendations(inputs: HealthInputs, risk_level: str) -> dict:
    """Return a structured bundle of advice the UI can render."""
    return {
        "headline": _HEADLINES.get(risk_level, ""),
        "diet": _diet(inputs),
        "exercise": _exercise(inputs),
        "sleep": _sleep(inputs),
        "stress_habits": _stress_and_habits(inputs),
    }
