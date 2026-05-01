"""Resave model artifacts with a compatible pickle protocol."""

import pickle
import sys
from pathlib import Path


def fix_model_files():
    models_dir = Path("artifacts") / "models"
    model_files = [
        "xgboost_default_model.pkl",
        "lightgbm_default_model.pkl",
        "scorecard_model.pkl",
        "scorecard_woe_mapping.pkl",
        "scorecard_params.pkl",
        "scorecard_feature_names.pkl",
        "scaler.pkl",
        "label_encoders.pkl",
        "feature_names.pkl",
        "fill_params.pkl",
        "calibration_params.pkl",
        "model_metadata.pkl",
        "risk_distribution.pkl",
    ]

    print(f"Python version: {sys.version}")
    print("Start rewriting model files...")

    for model_file in model_files:
        model_path = models_dir / model_file
        if not model_path.exists():
            print(f"Skip: {model_file} (missing)")
            continue

        try:
            with open(model_path, "rb") as file:
                model = pickle.load(file)

            temp_path = models_dir / f"{model_file}.tmp"
            with open(temp_path, "wb") as file:
                pickle.dump(model, file, protocol=4)

            temp_path.replace(model_path)
            print(f"Rewritten: {model_file}")
        except Exception as exc:
            print(f"Failed: {model_file} - {exc}")

    print("Done")


if __name__ == "__main__":
    fix_model_files()
