# Smart Diet Recommendation System

An end-to-end AI-powered dietary recommendation system using a Multilayer Perceptron (MLP) trained on 5,000 synthetic patient profiles.

---

## 📁 Project Structure

```
Smart_Diet_Recommendation_System/
├── data/
│   └── diet_dataset.csv            # Auto-generated synthetic dataset
├── models/
│   └── (created by run_pipeline.py: trained models + preprocessing artifacts, not committed)
├── plots/
│   ├── loss_curve.png
│   ├── accuracy_curve.png
│   ├── jaccard_curve.png
│   ├── confusion_matrix.png
│   └── comparative_performance.png
├── src/
│   ├── generate_dataset.py         # Synthetic data generation (5,000 samples)
│   ├── preprocess.py               # Imputation + OHE + Z-score + SMOTE
│   ├── train.py                    # MLP training with grid search + callbacks
│   ├── baselines.py                # XGBoost + SVM training
│   ├── evaluate.py                 # Metrics + plot generation
│   └── predict.py                  # Inference helper
├── api/
│   └── app.py                      # Flask REST API
├── dashboard/
│   └── app.py                      # Streamlit interactive dashboard
├── run_pipeline.py                 # Master pipeline script
└── requirements.txt
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Full Pipeline

```bash
# Full pipeline (includes grid search and SVM — takes ~20-30 mins)
python run_pipeline.py

# Fast mode (skip grid search, skip SVM for speed)
python run_pipeline.py --skip-gridsearch --skip-baselines
```

Or run steps individually:

```bash
python src/generate_dataset.py       # Step 1: Generate dataset
python src/train.py --skip-gridsearch  # Step 2: Train MLP
python src/baselines.py              # Step 3: Train baselines
python src/predict.py                # Step 4: Test sample patients
```

### 3. Launch the Flask API

```bash
python api/app.py
```

Test it:
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"Age": 69, "Gender": "Male", "Height_cm": 151, "Weight_kg": 91.2,
       "BP_Systolic": 187, "BP_Diastolic": 112, "Cholesterol": 174.0,
       "Blood_Glucose": 92.0, "Disease_Type": "Obesity", "Severity": "Moderate",
       "Fruit_Frequency": 3, "Vegetable_Frequency": 3, "Fast_Food_Frequency": 3,
       "Daily_Caloric_Intake": 2335, "Hydration_L": 1.8, "Weekly_Exercise_Hrs": 5.5,
       "Activity_Level": "Moderately Active", "Sleep_Duration": 6.5,
       "Occupation": "Sedentary", "Allergies": "Peanuts", "Dietary_Restrictions": "None"}'
```

### 4. Launch the Streamlit Dashboard

```bash
streamlit run dashboard/app.py
```

---

## 🧠 MLP Architecture

| Layer | Neurons | Activation | Regularization |
|-------|---------|------------|----------------|
| Input | N (features) | — | — |
| Hidden 1 | 256 | ReLU | BatchNorm + 30% Dropout + L2 |
| Hidden 2 | 128 | ReLU | BatchNorm + 25% Dropout + L2 |
| Hidden 3 | 64 | ReLU | L2 (λ=1e-4) |
| Output | 4 | Softmax | — |

- **Optimizer**: Adam (lr=0.001), ReduceLROnPlateau (factor=0.5, patience=5)
- **Loss**: Categorical Cross-Entropy
- **Training**: Max 100 epochs, Batch size 64, Early stopping (patience=15)

---

## 📊 Results

Measured on the held-out test set (from `models/mlp_metrics.pkl` and `models/baseline_metrics.pkl` after running the pipeline):

| Model | Accuracy | Precision (macro) | Recall (macro) | F1-Score (macro) | Jaccard |
|-------|----------|-------------------|----------------|------------------|---------|
| **MLP (Ours)** | **0.884** | **0.888** | **0.884** | **0.883** | **0.791** |
| XGBoost | 0.902 | 0.903 | 0.902 | 0.902 | 0.822 |
| SVM (RBF) | 0.872 | 0.873 | 0.872 | 0.871 | 0.773 |

XGBoost slightly outperforms the MLP on this synthetic dataset; the MLP beats the SVM baseline.

### Training curves and evaluation

| Loss | Accuracy |
|---|---|
| ![Loss curve](plots/loss_curve.png) | ![Accuracy curve](plots/accuracy_curve.png) |

| Confusion matrix | Model comparison |
|---|---|
| ![Confusion matrix](plots/confusion_matrix.png) | ![Comparative performance](plots/comparative_performance.png) |

---

## 🩺 Diet Classes

| Class | Description |
|-------|-------------|
| Balanced Diet | All nutrients in appropriate proportions |
| Weight-Loss Diet | Calorie-restricted for safe weight reduction |
| High-Protein Diet | Emphasis on protein for muscle support |
| Low-Carbohydrate Diet | Reduced carbs to manage blood glucose |

---

## 🌐 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| GET | `/classes` | List diet classes |
| POST | `/predict` | Single patient prediction |
| POST | `/predict-batch` | Batch predictions |
| GET | `/sample-patients` | Run 3 paper sample patients |

---

## 📦 Tech Stack

- **ML Framework**: TensorFlow/Keras (MLP)
- **Baselines**: XGBoost, Scikit-learn (SVM)
- **Preprocessing**: Pandas, NumPy, Scikit-learn, imbalanced-learn (SMOTE)
- **API**: Flask
- **Dashboard**: Streamlit
- **Visualization**: Matplotlib, Seaborn
