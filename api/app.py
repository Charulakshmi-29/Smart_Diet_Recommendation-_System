
"""
api/app.py
----------
Flask RESTful API for the Smart Diet Recommendation System.

Endpoints:
  POST /predict        - Predict diet from a patient health profile JSON
  GET  /health         - Health check
  GET  /classes        - List all diet classes
  POST /predict-batch  - Batch predictions

Usage:
  python api/app.py
  curl -X POST http://localhost:5000/predict -H "Content-Type: application/json"
       -d '{"Age": 69, "Gender": "Male", ...}'
"""
import os
import sys
import json
from flask import Flask, request, jsonify, abort

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from src.predict import DietPredictor, DIET_CLASSES, SAMPLE_PATIENTS

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False

# Load predictor once at startup
predictor = None


def get_predictor():
    global predictor
    if predictor is None:
        models_dir = os.path.join(BASE_DIR, "models")
        try:
            predictor = DietPredictor(models_dir=models_dir)
        except FileNotFoundError as e:
            app.logger.error(str(e))
    return predictor


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health_check():
    """Health check endpoint."""
    pred = get_predictor()
    model_status = "ready" if pred is not None else "model_not_loaded"
    return jsonify({
        "status": "ok",
        "model": model_status,
        "service": "Smart Diet Recommendation API",
        "version": "1.0.0",
    })


@app.route("/classes", methods=["GET"])
def get_classes():
    """Return all diet classes."""
    return jsonify({
        "diet_classes": DIET_CLASSES,
        "count": len(DIET_CLASSES),
    })


@app.route("/predict", methods=["POST"])
def predict():
    """
    Predict the recommended diet for a patient health profile.

    Request Body (JSON):
    {
        "Age": 69,
        "Gender": "Male",
        "Occupation": "Sedentary",
        "Height_cm": 151,
        "Weight_kg": 91.2,
        "BP_Systolic": 187,
        "BP_Diastolic": 112,
        "Cholesterol": 174.0,
        "Blood_Glucose": 92.0,
        "Fruit_Frequency": 3,
        "Vegetable_Frequency": 3,
        "Fast_Food_Frequency": 3,
        "Daily_Caloric_Intake": 2335,
        "Hydration_L": 1.8,
        "Weekly_Exercise_Hrs": 5.5,
        "Activity_Level": "Moderately Active",
        "Sleep_Duration": 6.5,
        "Disease_Type": "Obesity",
        "Severity": "Moderate",
        "Allergies": "Peanuts",
        "Dietary_Restrictions": "None"
    }

    Response (JSON):
    {
        "diet_recommendation": "Low-Carbohydrate Diet",
        "confidence": 0.847,
        "all_probabilities": {
            "Balanced Diet": 0.06,
            "Weight-Loss Diet": 0.07,
            "High-Protein Diet": 0.02,
            "Low-Carbohydrate Diet": 0.85
        }
    }
    """
    if not request.is_json:
        abort(400, description="Request must be JSON with Content-Type: application/json")

    data = request.get_json()
    if not data:
        abort(400, description="Empty JSON payload")

    pred = get_predictor()
    if pred is None:
        abort(503, description="Model not loaded. Please train the model first by running `python src/train.py`.")

    try:
        result = pred.predict(data)
        return jsonify({
            "status": "success",
            "input_received": len(data),
            **result,
        })
    except Exception as e:
        abort(500, description=f"Prediction error: {str(e)}")


@app.route("/predict-batch", methods=["POST"])
def predict_batch():
    """
    Predict for multiple patients at once.

    Request Body (JSON):
    {
        "patients": [
            {"Age": 69, "Gender": "Male", ...},
            {"Age": 79, "Gender": "Female", ...}
        ]
    }
    """
    if not request.is_json:
        abort(400, description="Request must be JSON")

    data = request.get_json()
    patients = data.get("patients", [])
    if not patients:
        abort(400, description="'patients' list is required and must be non-empty")

    pred = get_predictor()
    if pred is None:
        abort(503, description="Model not loaded.")

    results = []
    for i, patient in enumerate(patients):
        try:
            result = pred.predict(patient)
            results.append({"patient_index": i, "status": "success", **result})
        except Exception as e:
            results.append({"patient_index": i, "status": "error", "error": str(e)})

    return jsonify({
        "status": "success",
        "total": len(patients),
        "results": results,
    })


@app.route("/sample-patients", methods=["GET"])
def sample_patients():
    """Return the 3 sample patient profiles from the paper."""
    pred = get_predictor()
    results = {}
    if pred:
        for name, profile in SAMPLE_PATIENTS.items():
            try:
                r = pred.predict(profile)
                results[name] = {"profile": profile, "prediction": r}
            except Exception as e:
                results[name] = {"profile": profile, "error": str(e)}
    return jsonify(results)


# ── Error handlers ─────────────────────────────────────────────────────────────
@app.errorhandler(400)
def bad_request(e):
    return jsonify({"error": "Bad Request", "message": str(e.description)}), 400


@app.errorhandler(503)
def service_unavailable(e):
    return jsonify({"error": "Service Unavailable", "message": str(e.description)}), 503


@app.errorhandler(500)
def internal_error(e):
    return jsonify({"error": "Internal Server Error", "message": str(e.description)}), 500


if __name__ == "__main__":
    print("=" * 60)
    print("  Smart Diet Recommendation API")
    print("  Running at http://localhost:5000")
    print("  Endpoints:")
    print("    GET  /health")
    print("    GET  /classes")
    print("    POST /predict")
    print("    POST /predict-batch")
    print("    GET  /sample-patients")
    print("=" * 60)
    app.run(host="0.0.0.0", port=5000, debug=False)
