"""
run_pipeline.py
---------------
Master script to run the complete Smart Diet Recommendation pipeline:
  1. Generate synthetic dataset
  2. Train MLP model (with optional grid search)
  3. Train baseline models (XGBoost + SVM)
  4. Predict on sample patients
  5. Print full evaluation report
"""
import os
import sys
import argparse

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)


def main():
    parser = argparse.ArgumentParser(description="Smart Diet Recommendation Pipeline")
    parser.add_argument("--skip-gridsearch", action="store_true",
                        help="Skip 5-fold grid search (faster execution)")
    parser.add_argument("--skip-baselines", action="store_true",
                        help="Skip XGBoost and SVM baseline training")
    parser.add_argument("--data-only", action="store_true",
                        help="Only generate the dataset and exit")
    args = parser.parse_args()

    print("=" * 65)
    print("  Smart Diet Recommendation System — Full Pipeline")
    print("=" * 65)

    # Step 1: Generate dataset
    print("\n[STEP 1/4] Generating synthetic dataset ...")
    from src.generate_dataset import generate_dataset
    data_path = os.path.join(BASE_DIR, "data", "diet_dataset.csv")
    generate_dataset(data_path)

    if args.data_only:
        print("[[OK]] Dataset generated. Exiting (--data-only flag set).")
        return

    # Step 2: Train MLP
    print("\n[STEP 2/4] Training MLP model ...")
    from src.train import train
    import joblib
    model, history, mlp_metrics = train(skip_gridsearch=args.skip_gridsearch)

    # Save MLP metrics for baselines comparison
    models_dir = os.path.join(BASE_DIR, "models")
    joblib.dump(mlp_metrics, os.path.join(models_dir, "mlp_metrics.pkl"))

    # Step 3: Train baselines
    if not args.skip_baselines:
        print("\n[STEP 3/4] Training baseline models (XGBoost + SVM) ...")
        from src.baselines import run_baselines
        run_baselines()
    else:
        print("\n[STEP 3/4] Skipping baselines (--skip-baselines flag set).")

    # Step 4: Sample predictions
    print("\n[STEP 4/4] Running sample patient predictions ...")
    from src.predict import DietPredictor, SAMPLE_PATIENTS
    predictor = DietPredictor(models_dir=models_dir)
    print("\nSample Patient Predictions (from research paper):")
    print("=" * 65)
    for name, profile in SAMPLE_PATIENTS.items():
        result = predictor.predict(profile)
        print(f"\n{name}:")
        print(f"  Recommended Diet : {result['diet_recommendation']}")
        print(f"  Confidence       : {result['confidence']:.2%}")
        for diet, prob in result["all_probabilities"].items():
            bar = "=" * int(prob * 25)
            print(f"  {diet:<28} {prob:.2%}  {bar}")

    print("\n" + "=" * 65)
    print("  Pipeline Complete!")
    print("=" * 65)
    print("\nTo start the Flask API:")
    print("  python api/app.py")
    print("\nTo start the Streamlit dashboard:")
    print("  streamlit run dashboard/app.py")
    print("\nGenerated plots are saved in: ./plots/")
    print("Trained model saved in:       ./models/mlp_model/")


if __name__ == "__main__":
    main()
