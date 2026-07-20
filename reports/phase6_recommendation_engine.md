# Phase 6 — Recommendation Engine

Module: `app/recommendation_engine.py`

## Design choice — rule-driven, not class-driven
Recommendations are produced from **specific input thresholds**, not from the
predicted class alone. Why:

- Two patients can both end up in *Medium* for very different reasons (one
  is sedentary with normal vitals, another is active but a heavy drinker).
  A pure class-conditioned template would give them the same generic advice.
- Rule-driven advice is **auditable**. A clinician reading the output can
  verify *"the BMI tip fired because BMI ≥ 30"* without re-running the model.
- It keeps the recommendation layer **stable when the model is retrained**.

The predicted `Risk_Level` is only used to pick a top-line headline; every
bullet inside the four advice buckets is independently triggered by an
input threshold.

## Output structure
```python
{
  "headline": str,          # one-line framing keyed to the predicted band
  "diet": list[str],
  "exercise": list[str],
  "sleep": list[str],
  "stress_habits": list[str]
}
```

## Triggers (summary)

### Diet
| Trigger                                       | Suggestion                                                   |
| --------------------------------------------- | ------------------------------------------------------------ |
| BMI ≥ 30                                      | 500 kcal/day deficit, Mediterranean-style plate              |
| BMI 25–30                                     | Replace refined carbs, more vegetables                       |
| BMI < 18.5                                    | Add nutrient-dense calories, 4–5 small meals                 |
| Calories > 2,800                              | Log meals, trim biggest portion                              |
| Calories < 1,500                              | Ensure adequate protein (>1 g/kg)                            |
| Diabetic = Yes                                | <25 g/day added sugar, low-GI focus                          |
| BP ≥ 130 / 80                                 | DASH diet, <2 g/day sodium, more potassium                   |

### Exercise
| Trigger                                       | Suggestion                                                   |
| --------------------------------------------- | ------------------------------------------------------------ |
| Steps < 5,000                                 | Target 7,500+, two 20-minute walks                           |
| Steps 5,000–7,999                             | Push toward 10,000                                           |
| Exercise < 2.5 h/week                         | 150 min moderate cardio + 2 strength sessions                |
| Exercise 2.5–5 h/week                         | Add 1–2 resistance sessions                                  |
| Heart disease = Yes                           | Zone 2 (60–70% HRmax), clear HIIT with cardiologist          |
| Resting HR ≥ 100                              | Aerobic base-building before intensity                       |
| HR < 60 and exercise < 3 h/week               | Possible deconditioning — start with walking + check-up      |

### Sleep
| Trigger                                       | Suggestion                                                   |
| --------------------------------------------- | ------------------------------------------------------------ |
| Sleep < 6 h                                   | Aim for 7–8 h, fixed bedtime, no screens 30 min before bed   |
| Sleep > 9 h                                   | Track sleep efficiency — long sleep can mask poor quality    |
| 7–9 h                                         | "Healthy range — preserve weekend wake time"                 |

### Stress & habits
| Trigger                                       | Suggestion                                                   |
| --------------------------------------------- | ------------------------------------------------------------ |
| Smoker = Yes                                  | Cessation programme / NRT                                    |
| Alcohol ≥ 14/week                             | Cut to ≤ 7, three alcohol-free days                          |
| Alcohol 7–13/week                             | Keep ≤ 7, avoid daily drinking                               |
| Always                                        | 5-min daily breathing / meditation                           |

## Example
Input: 55-yr-old male, BMI 31, 3,500 steps/day, 5.5 h sleep, BP 145/92,
HR 102, smoker, 10 drinks/week, diabetic.

Output:
- **Headline:** *Elevated risk detected — schedule a consultation with a physician and act on the suggestions below.*
- **Diet:** BMI obese-range deficit advice; diabetic sugar/GI rule; DASH/sodium rule.
- **Exercise:** steps-below-sedentary rule; <WHO-guidance exercise rule; high-HR rule.
- **Sleep:** short-sleep rule.
- **Stress & habits:** smoker cessation; moderate-alcohol rule; default meditation.
