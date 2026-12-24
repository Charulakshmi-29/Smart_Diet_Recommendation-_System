"""
train.py
--------
Trains the MLP model as specified in the paper:
  - Hidden Layer 1: 256 neurons, ReLU, BatchNorm, 30% Dropout
  - Hidden Layer 2: 128 neurons, ReLU, BatchNorm, 25% Dropout
  - Hidden Layer 3: 64 neurons, ReLU
  - Output: 4 neurons, Softmax
  - Optimizer: Adam (lr=0.001), ReduceLROnPlateau (factor=0.5, patience=5)
  - Loss: Categorical Cross-Entropy
  - L2 regularization: lambda=1e-4 on all Dense layers
  - Early Stopping: patience=15, monitor val_loss
  - Batch size: 64, Max epochs: 100
  - Hyperparameter grid search with 5-fold CV
"""
import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

# Reproducibility
np.random.seed(42)
tf.random.set_seed(42)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from src.generate_dataset import generate_dataset
from src.preprocess import load_and_split


# ── Jaccard Callback ─────────────────────────────────────────────────────────
class JaccardCallback(keras.callbacks.Callback):
    """Records train and val Jaccard index per epoch without re-training."""

    def __init__(self, X_train, y_train, X_val, y_val):
        super().__init__()
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        self.train_jaccard = []
        self.val_jaccard = []

    def on_epoch_end(self, epoch, logs=None):
        from sklearn.metrics import jaccard_score
        y_tr = np.argmax(self.model.predict(self.X_train, verbose=0), axis=1)
        y_vl = np.argmax(self.model.predict(self.X_val, verbose=0), axis=1)
        tr_jac = jaccard_score(self.y_train, y_tr, average="macro", zero_division=0)
        vl_jac = jaccard_score(self.y_val, y_vl, average="macro", zero_division=0)
        self.train_jaccard.append(tr_jac)
        self.val_jaccard.append(vl_jac)
        if (epoch + 1) % 5 == 0:
            print(f"  [Jaccard] epoch={epoch+1} | train={tr_jac:.4f} | val={vl_jac:.4f}")


# ── Model factory ────────────────────────────────────────────────────────────
def build_mlp(input_dim: int, learning_rate: float = 0.001, l2_lambda: float = 1e-4) -> keras.Model:
    """Build the MLP architecture exactly as specified."""
    reg = regularizers.l2(l2_lambda)

    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),

        # Hidden Layer 1: 256, ReLU, BN, 30% Dropout
        layers.Dense(256, activation="relu", kernel_regularizer=reg, name="dense_1"),
        layers.BatchNormalization(name="bn_1"),
        layers.Dropout(0.30, name="dropout_1"),

        # Hidden Layer 2: 128, ReLU, BN, 25% Dropout
        layers.Dense(128, activation="relu", kernel_regularizer=reg, name="dense_2"),
        layers.BatchNormalization(name="bn_2"),
        layers.Dropout(0.25, name="dropout_2"),

        # Hidden Layer 3: 64, ReLU (no dropout)
        layers.Dense(64, activation="relu", kernel_regularizer=reg, name="dense_3"),

        # Output Layer: 4, Softmax
        layers.Dense(4, activation="softmax", kernel_regularizer=reg, name="output"),
    ], name="MLP_Diet_Recommender")

    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ── Hyperparameter grid search via manual CV ──────────────────────────────────
def grid_search_cv(X_train, y_train, input_dim, n_folds=5):
    """
    Manual 5-fold CV grid search over learning_rate and l2_lambda.
    Returns the best hyperparameters found.
    """
    from sklearn.model_selection import StratifiedKFold

    param_grid = [
        {"lr": 0.001, "l2": 1e-4},
        {"lr": 0.0005, "l2": 1e-4},
        {"lr": 0.001, "l2": 1e-3},
    ]

    print("\n[Grid Search] Running 5-fold hyperparameter grid search ...")
    best_score = -np.inf
    best_params = param_grid[0]

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

    for params in param_grid:
        fold_accuracies = []
        for fold, (tr_idx, vl_idx) in enumerate(skf.split(X_train, y_train)):
            tf.keras.backend.clear_session()
            model = build_mlp(input_dim, params["lr"], params["l2"])
            model.fit(
                X_train[tr_idx], y_train[tr_idx],
                validation_data=(X_train[vl_idx], y_train[vl_idx]),
                epochs=30, batch_size=64, verbose=0,
            )
            _, acc = model.evaluate(X_train[vl_idx], y_train[vl_idx], verbose=0)
            fold_accuracies.append(acc)
            print(f"   Params {params} | Fold {fold+1} val_acc={acc:.4f}")

        mean_acc = np.mean(fold_accuracies)
        print(f"  -> Mean val_acc={mean_acc:.4f} for {params}")
        if mean_acc > best_score:
            best_score = mean_acc
            best_params = params

    print(f"\n[OK] Best params: {best_params} | Mean val_acc: {best_score:.4f}")
    return best_params


# ── Main training routine ─────────────────────────────────────────────────────
def train(skip_gridsearch: bool = False):
    """Full training pipeline."""
    data_path = os.path.join(BASE_DIR, "data", "diet_dataset.csv")
    models_dir = os.path.join(BASE_DIR, "models")
    plots_dir = os.path.join(BASE_DIR, "plots")
    checkpoint_path = os.path.join(models_dir, "best_mlp_checkpoint.keras")

    # 1. Generate dataset if not present
    if not os.path.exists(data_path):
        generate_dataset(data_path)

    # 2. Preprocess
    X_train, X_val, X_test, y_train, y_val, y_test, label_encoder = load_and_split(
        csv_path=data_path,
        models_dir=models_dir,
    )
    input_dim = X_train.shape[1]
    print(f"[OK] Input dimension: {input_dim}")

    # 3. Hyperparameter grid search
    if skip_gridsearch:
        best_params = {"lr": 0.001, "l2": 1e-4}
        print("[!] Skipping grid search -- using default params.")
    else:
        best_params = grid_search_cv(X_train, y_train, input_dim)

    # 4. Build and train final model
    tf.keras.backend.clear_session()
    model = build_mlp(input_dim, best_params["lr"], best_params["l2"])
    model.summary()

    # Jaccard callback records Jaccard per epoch during training
    jaccard_cb = JaccardCallback(X_train, y_train, X_val, y_val)

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=15,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1,
        ),
        jaccard_cb,
    ]

    print("\n[Training] MLP (max 100 epochs, batch_size=64) ...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=100,
        batch_size=64,
        callbacks=callbacks,
        verbose=1,
    )

    train_jaccard = jaccard_cb.train_jaccard
    val_jaccard = jaccard_cb.val_jaccard

    # 5. Save final model
    mlp_save_path = os.path.join(models_dir, "mlp_model.keras")
    model.save(mlp_save_path)
    print(f"[OK] Final model saved to {mlp_save_path}")

    # 6. Generate plots
    from src.evaluate import plot_training_curves, plot_confusion_matrix, compute_metrics, print_metrics_table
    os.makedirs(plots_dir, exist_ok=True)
    plot_training_curves(history, train_jaccard, val_jaccard, plots_dir)

    # 7. Evaluate on test set
    print("\n[Eval] Evaluating on test set ...")
    y_pred_proba = model.predict(X_test)
    y_pred = np.argmax(y_pred_proba, axis=1)
    metrics = compute_metrics(y_test, y_pred, y_pred_proba, label="MLP")
    print_metrics_table({"MLP": metrics})

    plot_confusion_matrix(y_test, y_pred, label_encoder.classes_, plots_dir)

    # Save test data for baselines comparison
    import joblib
    joblib.dump((X_test, y_test), os.path.join(models_dir, "test_data.pkl"))
    joblib.dump((X_train, y_train, X_val, y_val), os.path.join(models_dir, "train_val_data.pkl"))

    print("\n[OK] Training complete!")
    return model, history, metrics


if __name__ == "__main__":
    skip = "--skip-gridsearch" in sys.argv
    train(skip_gridsearch=skip)
