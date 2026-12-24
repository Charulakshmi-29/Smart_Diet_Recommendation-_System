"""
preprocess.py
-------------
Preprocessing pipeline:
  1. Median imputation for numerical, mode for categorical missing values
  2. One-hot encoding for categorical variables
  3. Z-score normalization for all numerical features
  4. SMOTE for class imbalance handling (applied only on training set)

Fitted artifacts are saved to models/ for reuse during inference.
"""
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

# ── Column definitions ──────────────────────────────────────────────────────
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

TARGET_COL = "Diet_Label"
DIET_CLASSES = ["Balanced Diet", "Weight-Loss Diet", "High-Protein Diet", "Low-Carbohydrate Diet"]


# ── Preprocessing pipeline ──────────────────────────────────────────────────
def build_preprocessing_pipeline(df: pd.DataFrame):
    """
    Fit all preprocessing transformers on the provided DataFrame (training data).
    Returns:
        num_imputer, cat_imputer, scaler, label_encoder, ohe_columns
    """
    # 1. Imputation (fit on training data only)
    num_imputer = SimpleImputer(strategy="median")
    num_imputer.fit(df[NUMERICAL_COLS])

    cat_imputer = SimpleImputer(strategy="most_frequent")
    cat_imputer.fit(df[CATEGORICAL_COLS])

    # 2. Compute OHE columns on training data (after imputation)
    cat_imputed = pd.DataFrame(
        cat_imputer.transform(df[CATEGORICAL_COLS]),
        columns=CATEGORICAL_COLS
    )
    ohe_df = pd.get_dummies(cat_imputed, columns=CATEGORICAL_COLS).astype(float)
    ohe_columns = ohe_df.columns.tolist()

    # 3. Scaler (fit on numerical + ohe combined)
    num_imputed = pd.DataFrame(
        num_imputer.transform(df[NUMERICAL_COLS]),
        columns=NUMERICAL_COLS
    )
    combined = pd.concat([num_imputed.reset_index(drop=True), ohe_df.reset_index(drop=True)], axis=1)
    scaler = StandardScaler()
    scaler.fit(combined)

    # 4. Label encoder for target
    label_encoder = LabelEncoder()
    label_encoder.fit(DIET_CLASSES)

    return num_imputer, cat_imputer, scaler, label_encoder, ohe_columns


def apply_preprocessing(df: pd.DataFrame, num_imputer, cat_imputer, scaler, ohe_columns):
    """
    Apply fitted transformers to a feature DataFrame.
    Returns a numpy array of normalized features.
    """
    # 1. Impute
    num_vals = pd.DataFrame(
        num_imputer.transform(df[NUMERICAL_COLS]),
        columns=NUMERICAL_COLS
    )
    cat_vals = pd.DataFrame(
        cat_imputer.transform(df[CATEGORICAL_COLS]),
        columns=CATEGORICAL_COLS,
        index=df.index
    )

    # 2. One-hot encode
    ohe_df = pd.get_dummies(cat_vals, columns=CATEGORICAL_COLS).astype(float)
    # Align columns to training set (fill missing with 0)
    ohe_df = ohe_df.reindex(columns=ohe_columns, fill_value=0.0)

    # 3. Combine and normalize
    combined = pd.concat([num_vals.reset_index(drop=True), ohe_df.reset_index(drop=True)], axis=1)
    X = scaler.transform(combined)
    return X


def load_and_split(
    csv_path: str,
    test_size: float = 0.10,
    val_size: float = 0.10,
    apply_smote: bool = True,
    models_dir: str = "../models",
):
    """
    Full pipeline: load CSV -> preprocess -> stratified split -> SMOTE on train.
    Saves fitted transformers to models_dir/.
    Returns: X_train, X_val, X_test, y_train, y_val, y_test, label_encoder
    """
    df = pd.read_csv(csv_path)
    print(f"[[OK]] Loaded dataset: {df.shape}")

    # Encode target
    le = LabelEncoder()
    le.fit(DIET_CLASSES)
    y = le.transform(df[TARGET_COL])

    # Stratified 80/10/10 split
    X_raw = df.drop(columns=[TARGET_COL])
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X_raw, y, test_size=test_size, stratify=y, random_state=42
    )
    relative_val = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=relative_val, stratify=y_trainval, random_state=42
    )
    print(f"[[OK]] Split — Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    # Fit preprocessing on training set only
    num_imputer, cat_imputer, scaler, label_encoder, ohe_columns = build_preprocessing_pipeline(X_train)

    # Apply to all splits
    X_train_proc = apply_preprocessing(X_train, num_imputer, cat_imputer, scaler, ohe_columns)
    X_val_proc = apply_preprocessing(X_val, num_imputer, cat_imputer, scaler, ohe_columns)
    X_test_proc = apply_preprocessing(X_test, num_imputer, cat_imputer, scaler, ohe_columns)
    print(f"[[OK]] Preprocessing complete. Feature dim: {X_train_proc.shape[1]}")

    # Apply SMOTE to training set only
    if apply_smote:
        smote = SMOTE(random_state=42)
        X_train_proc, y_train = smote.fit_resample(X_train_proc, y_train)
        print(f"[[OK]] SMOTE applied. New train size: {X_train_proc.shape[0]}")

    # Save artifacts
    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(num_imputer, os.path.join(models_dir, "num_imputer.pkl"))
    joblib.dump(cat_imputer, os.path.join(models_dir, "cat_imputer.pkl"))
    joblib.dump(scaler, os.path.join(models_dir, "scaler.pkl"))
    joblib.dump(label_encoder, os.path.join(models_dir, "label_encoder.pkl"))
    joblib.dump(ohe_columns, os.path.join(models_dir, "ohe_columns.pkl"))
    print(f"[[OK]] Preprocessing artifacts saved to {models_dir}")

    return X_train_proc, X_val_proc, X_test_proc, y_train, y_val, y_test, label_encoder


def load_preprocessing_artifacts(models_dir: str = "../models"):
    """Load previously saved preprocessing artifacts."""
    num_imputer = joblib.load(os.path.join(models_dir, "num_imputer.pkl"))
    cat_imputer = joblib.load(os.path.join(models_dir, "cat_imputer.pkl"))
    scaler = joblib.load(os.path.join(models_dir, "scaler.pkl"))
    label_encoder = joblib.load(os.path.join(models_dir, "label_encoder.pkl"))
    ohe_columns = joblib.load(os.path.join(models_dir, "ohe_columns.pkl"))
    return num_imputer, cat_imputer, scaler, label_encoder, ohe_columns
