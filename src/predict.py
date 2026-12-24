"""
predict.py
----------
Inference helper used by both the Flask API and Streamlit dashboard.
Loads the saved MLP model and preprocessing artifacts, then runs
the exact same pipeline used during training on new patient profiles.
"""
import os
import sys
import joblib
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

DIET_CLASSES = ["Balanced Diet", "Weight-Loss Diet", "High-Protein Diet", "Low-Carbohydrate Diet"]

NUMERICAL_COLS = [
    "Age", "Height_cm", "Weight_kg", "BMI",
    "BP_Systolic", "BP_Diastolic", "Cholesterol", "Blood_Glucose",
    "Fruit_Frequency", "Vegetable_Frequency", "Fast_Food_Frequency",
    "Daily_Caloric_Intake", "Hydration_L",
    "Weekly_Exercise_Hrs", "Sleep_Duration",
]
CATEGORICAL_COLS = [
    "Gender", "Occupation", "Activity_Level",
    "Disease_Type", "Severity", "Allergies", "Dietary_Restrictions",
]


class DietPredictor:
    """Loads the MLP model + preprocessing artifacts and performs inference."""

    def __init__(self, models_dir: str = None):
        if models_dir is None:
            models_dir = os.path.join(BASE_DIR, "models")
        self.models_dir = models_dir
        self._load_artifacts()

    def _load_artifacts(self):
        import tensorflow as tf

        mlp_path = os.path.join(self.models_dir, "mlp_model.keras")
        if not os.path.exists(mlp_path):
            raise FileNotFoundError(
                f"MLP model not found at {mlp_path}. "
                "Please run `python src/train.py` first."
            )
        self.model = tf.keras.models.load_model(mlp_path)

        self.num_imputer = joblib.load(os.path.join(self.models_dir, "num_imputer.pkl"))
        self.cat_imputer = joblib.load(os.path.join(self.models_dir, "cat_imputer.pkl"))
        self.scaler = joblib.load(os.path.join(self.models_dir, "scaler.pkl"))
        self.label_encoder = joblib.load(os.path.join(self.models_dir, "label_encoder.pkl"))
        self.ohe_columns = joblib.load(os.path.join(self.models_dir, "ohe_columns.pkl"))

    def _compute_bmi(self, profile: dict) -> float:
        """Compute BMI if not provided."""
        if "BMI" in profile and profile["BMI"] is not None:
            return float(profile["BMI"])
        h = float(profile.get("Height_cm", 170))
        w = float(profile.get("Weight_kg", 70))
        return round(w / (h / 100) ** 2, 2)

    def preprocess(self, profile: dict) -> np.ndarray:
        """
        Apply the exact same preprocessing pipeline as training.
        profile: dict with keys matching column names.
        Returns: normalized feature vector (1, n_features)
        """
        from src.preprocess import apply_preprocessing

        profile = dict(profile)
        profile["BMI"] = self._compute_bmi(profile)

        # Build a single-row DataFrame
        df = pd.DataFrame([profile])

        # Ensure all expected columns exist
        for col in NUMERICAL_COLS:
            if col not in df.columns:
                df[col] = np.nan
        for col in CATEGORICAL_COLS:
            if col not in df.columns:
                df[col] = np.nan

        X = apply_preprocessing(df, self.num_imputer, self.cat_imputer, self.scaler, self.ohe_columns)
        return X

    def predict(self, profile: dict) -> dict:
        """
        Run inference on a patient profile dict.
        Returns:
            {
                "diet_recommendation": str,
                "confidence": float,
                "all_probabilities": {diet_class: prob, ...}
            }
        """
        X = self.preprocess(profile)
        proba = self.model.predict(X, verbose=0)[0]
        pred_idx = int(np.argmax(proba))
        pred_label = DIET_CLASSES[pred_idx]
        confidence = float(proba[pred_idx])
        all_probs = {DIET_CLASSES[i]: float(proba[i]) for i in range(len(DIET_CLASSES))}

        return {
            "diet_recommendation": pred_label,
            "confidence": confidence,
            "all_probabilities": all_probs,
        }


# ── Sample patient profiles (from paper) ──────────────────────────────────────
SAMPLE_PATIENTS = {
    "Patient 1": {
        "Age": 69, "Gender": "Male", "Occupation": "Sedentary",
        "Height_cm": 151, "Weight_kg": 91.2,
        "BP_Systolic": 187, "BP_Diastolic": 112,
        "Cholesterol": 174.0, "Blood_Glucose": 92.0,
        "Fruit_Frequency": 3, "Vegetable_Frequency": 3, "Fast_Food_Frequency": 3,
        "Daily_Caloric_Intake": 2335, "Hydration_L": 1.8,
        "Weekly_Exercise_Hrs": 5.5, "Activity_Level": "Moderately Active",
        "Sleep_Duration": 6.5, "Disease_Type": "Obesity",
        "Severity": "Moderate", "Allergies": "Peanuts",
        "Dietary_Restrictions": "None",
    },
    "Patient 2": {
        "Age": 79, "Gender": "Female", "Occupation": "Sedentary",
        "Height_cm": 150, "Weight_kg": 82.7,
        "BP_Systolic": 115, "BP_Diastolic": 74,
        "Cholesterol": 176.0, "Blood_Glucose": 199.5,
        "Fruit_Frequency": 3, "Vegetable_Frequency": 4, "Fast_Food_Frequency": 2,
        "Daily_Caloric_Intake": 2672, "Hydration_L": 1.5,
        "Weekly_Exercise_Hrs": 4.8, "Activity_Level": "Lightly Active",
        "Sleep_Duration": 7.0, "Disease_Type": "Diabetes",
        "Severity": "Mild", "Allergies": "Gluten",
        "Dietary_Restrictions": "Low_Sugar",
    },
    "Patient 3": {
        "Age": 61, "Gender": "Female", "Occupation": "Office Worker",
        "Height_cm": 170, "Weight_kg": 109.7,
        "BP_Systolic": 119, "BP_Diastolic": 78,
        "Cholesterol": 244.3, "Blood_Glucose": 149.5,
        "Fruit_Frequency": 2, "Vegetable_Frequency": 3, "Fast_Food_Frequency": 4,
        "Daily_Caloric_Intake": 2790, "Hydration_L": 2.0,
        "Weekly_Exercise_Hrs": 7.1, "Activity_Level": "Moderately Active",
        "Sleep_Duration": 7.5, "Disease_Type": "Hypertension",
        "Severity": "Severe", "Allergies": "Peanuts",
        "Dietary_Restrictions": "None",
    },
}


if __name__ == "__main__":
    print("Loading predictor ...")
    predictor = DietPredictor()
    print("[[OK]] Predictor loaded.\n")

    for name, profile in SAMPLE_PATIENTS.items():
        result = predictor.predict(profile)
        print(f"{'─' * 50}")
        print(f"{name}")
        print(f"  Recommendation : {result['diet_recommendation']}")
        print(f"  Confidence     : {result['confidence']:.2%}")
        print(f"  All Probs:")
        for diet, prob in result["all_probabilities"].items():
            bar = "█" * int(prob * 30)
            print(f"    {diet:<25} {prob:.2%}  {bar}")
