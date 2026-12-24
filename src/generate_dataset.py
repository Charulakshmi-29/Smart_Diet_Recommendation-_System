"""
generate_dataset.py
-------------------
Generates a synthetic clinical dataset of 5,000 samples with 4 balanced diet classes
(1,250 each) based on 18 clinically meaningful input features.

Diet Classes:
    0 - Balanced Diet
    1 - Weight-Loss Diet
    2 - High-Protein Diet
    3 - Low-Carbohydrate Diet
"""
import os
import numpy as np
import pandas as pd

np.random.seed(42)

DIET_CLASSES = ["Balanced Diet", "Weight-Loss Diet", "High-Protein Diet", "Low-Carbohydrate Diet"]
N_PER_CLASS = 1250
TOTAL = N_PER_CLASS * len(DIET_CLASSES)

GENDERS = ["Male", "Female"]
OCCUPATIONS = ["Sedentary", "Active", "Athlete", "Office Worker", "Manual Labor"]
ACTIVITY_LEVELS = ["Sedentary", "Lightly Active", "Moderately Active", "Very Active", "Extra Active"]
DISEASE_TYPES = ["None", "Diabetes", "Hypertension", "Obesity", "Cardiovascular", "Thyroid"]
SEVERITIES = ["None", "Mild", "Moderate", "Severe"]
ALLERGIES = ["None", "Peanuts", "Gluten", "Lactose", "Shellfish", "Tree Nuts"]
DIETARY_RESTRICTIONS = ["None", "Vegetarian", "Vegan", "Gluten_Free", "Low_Sugar", "Low_Sodium"]


def _generate_class_samples(diet_class_idx, n):
    """Generate n samples for a specific diet class with clinically realistic distributions."""
    np.random.seed(diet_class_idx * 100)
    rows = []

    for _ in range(n):
        gender = np.random.choice(GENDERS)
        age = int(np.clip(np.random.normal(50, 15), 18, 85))
        occupation = np.random.choice(OCCUPATIONS)

        # Anthropometric — vary by diet class
        if diet_class_idx == 0:  # Balanced
            bmi_target = np.random.normal(23, 2)
        elif diet_class_idx == 1:  # Weight-Loss
            bmi_target = np.random.normal(32, 4)
        elif diet_class_idx == 2:  # High-Protein
            bmi_target = np.random.normal(25, 3)
        else:  # Low-Carb
            bmi_target = np.random.normal(29, 4)

        bmi = float(np.clip(bmi_target, 18.5, 45.0))
        height = float(np.random.normal(168 if gender == "Male" else 158, 8))
        height = float(np.clip(height, 140, 200))
        weight = float(np.clip(bmi * (height / 100) ** 2, 40, 160))

        # Physiological — vary by diet class
        if diet_class_idx == 0:  # Balanced
            bp_sys = float(np.clip(np.random.normal(118, 10), 90, 180))
            bp_dia = float(np.clip(np.random.normal(76, 8), 60, 110))
            cholesterol = float(np.clip(np.random.normal(185, 25), 120, 280))
            glucose = float(np.clip(np.random.normal(90, 10), 70, 150))
        elif diet_class_idx == 1:  # Weight-Loss
            bp_sys = float(np.clip(np.random.normal(135, 15), 100, 200))
            bp_dia = float(np.clip(np.random.normal(87, 10), 65, 120))
            cholesterol = float(np.clip(np.random.normal(220, 30), 150, 300))
            glucose = float(np.clip(np.random.normal(105, 20), 75, 250))
        elif diet_class_idx == 2:  # High-Protein
            bp_sys = float(np.clip(np.random.normal(122, 12), 95, 185))
            bp_dia = float(np.clip(np.random.normal(79, 9), 62, 115))
            cholesterol = float(np.clip(np.random.normal(195, 28), 130, 270))
            glucose = float(np.clip(np.random.normal(95, 12), 72, 180))
        else:  # Low-Carb
            bp_sys = float(np.clip(np.random.normal(130, 18), 95, 200))
            bp_dia = float(np.clip(np.random.normal(84, 11), 62, 120))
            cholesterol = float(np.clip(np.random.normal(210, 35), 140, 290))
            glucose = float(np.clip(np.random.normal(150, 40), 80, 300))

        # Dietary behavior
        fruit_freq = int(np.clip(np.random.poisson(4 if diet_class_idx == 0 else 3), 0, 7))
        veg_freq = int(np.clip(np.random.poisson(5 if diet_class_idx in [0, 1] else 4), 0, 7))
        fast_food_freq = int(np.clip(np.random.poisson(1 if diet_class_idx == 0 else 3), 0, 7))

        if diet_class_idx == 0:
            caloric_intake = float(np.clip(np.random.normal(2000, 200), 1200, 3000))
        elif diet_class_idx == 1:
            caloric_intake = float(np.clip(np.random.normal(1600, 250), 1000, 2500))
        elif diet_class_idx == 2:
            caloric_intake = float(np.clip(np.random.normal(2500, 300), 1500, 4000))
        else:
            caloric_intake = float(np.clip(np.random.normal(2200, 300), 1200, 3500))

        hydration = float(np.clip(np.random.normal(2.0, 0.5), 0.5, 4.0))

        # Lifestyle
        if diet_class_idx == 2:  # High-Protein -> more exercise
            exercise_hrs = float(np.clip(np.random.normal(7, 2), 0, 20))
            activity_level = np.random.choice(["Moderately Active", "Very Active", "Extra Active"])
        elif diet_class_idx == 1:
            exercise_hrs = float(np.clip(np.random.normal(4, 2), 0, 15))
            activity_level = np.random.choice(["Sedentary", "Lightly Active", "Moderately Active"])
        else:
            exercise_hrs = float(np.clip(np.random.normal(5, 2), 0, 15))
            activity_level = np.random.choice(ACTIVITY_LEVELS)

        sleep_duration = float(np.clip(np.random.normal(7, 1), 4, 10))

        # Clinical
        if diet_class_idx == 3:  # Low-Carb -> Diabetes/Obesity skewed
            disease_type = np.random.choice(
                ["Diabetes", "Hypertension", "Obesity", "None", "Cardiovascular"],
                p=[0.35, 0.25, 0.20, 0.10, 0.10]
            )
        elif diet_class_idx == 1:
            disease_type = np.random.choice(
                ["Obesity", "Hypertension", "None", "Diabetes", "Cardiovascular"],
                p=[0.40, 0.20, 0.15, 0.15, 0.10]
            )
        elif diet_class_idx == 2:
            disease_type = np.random.choice(
                ["None", "Cardiovascular", "Thyroid", "Hypertension", "Diabetes"],
                p=[0.40, 0.20, 0.20, 0.10, 0.10]
            )
        else:
            disease_type = np.random.choice(DISEASE_TYPES, p=[0.50, 0.12, 0.12, 0.10, 0.10, 0.06])

        severity = "None" if disease_type == "None" else np.random.choice(["Mild", "Moderate", "Severe"])
        allergy = np.random.choice(ALLERGIES)
        dietary_restriction = np.random.choice(DIETARY_RESTRICTIONS)

        rows.append({
            "Age": age,
            "Gender": gender,
            "Occupation": occupation,
            "Height_cm": round(height, 1),
            "Weight_kg": round(weight, 1),
            "BMI": round(bmi, 2),
            "BP_Systolic": round(bp_sys, 1),
            "BP_Diastolic": round(bp_dia, 1),
            "Cholesterol": round(cholesterol, 1),
            "Blood_Glucose": round(glucose, 1),
            "Fruit_Frequency": fruit_freq,
            "Vegetable_Frequency": veg_freq,
            "Fast_Food_Frequency": fast_food_freq,
            "Daily_Caloric_Intake": round(caloric_intake, 1),
            "Hydration_L": round(hydration, 2),
            "Weekly_Exercise_Hrs": round(exercise_hrs, 1),
            "Activity_Level": activity_level,
            "Sleep_Duration": round(sleep_duration, 1),
            "Disease_Type": disease_type,
            "Severity": severity,
            "Allergies": allergy,
            "Dietary_Restrictions": dietary_restriction,
            "Diet_Label": DIET_CLASSES[diet_class_idx],
        })

    return pd.DataFrame(rows)


def generate_dataset(output_path: str = "../data/diet_dataset.csv") -> pd.DataFrame:
    """Generate and save the full 5,000-sample dataset."""
    frames = [_generate_class_samples(i, N_PER_CLASS) for i in range(len(DIET_CLASSES))]
    df = pd.concat(frames, ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # Shuffle

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"[[OK]] Dataset saved to {output_path}")
    print(f"    Shape: {df.shape}")
    print(f"    Class distribution:\n{df['Diet_Label'].value_counts()}")
    return df


if __name__ == "__main__":
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    generate_dataset(os.path.join(base, "data", "diet_dataset.csv"))
