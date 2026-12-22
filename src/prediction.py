"""Predict attrition with the saved model.

Usage:
    python src/prediction.py                      # first 5 rows of the dataset
    python src/prediction.py --input new.csv --output predictions.csv
"""
import argparse

import joblib
import numpy as np
from tensorflow import keras

from preprocessing import (DATA_PATH, MODEL_PATH, PREPROCESSOR_PATH, TARGET,
                           load_data)


def load_artifacts():
    if not MODEL_PATH.exists() or not PREPROCESSOR_PATH.exists():
        raise FileNotFoundError("Run notebook/ann_training.ipynb first.")
    return keras.models.load_model(MODEL_PATH), joblib.load(PREPROCESSOR_PATH)


def predict(df, threshold=0.5):
    """Return a copy of df with attrition probability and label."""
    model, preprocessor = load_artifacts()
    features = df[list(preprocessor.feature_names_in_)]
    X = preprocessor.transform(features).astype("float32")
    probability = model.predict(X, verbose=0).ravel()

    result = df.copy()
    result["Attrition Probability"] = probability.round(4)
    result["Prediction"] = np.where(probability >= threshold, "Left", "Stayed")
    return result


def main():
    parser = argparse.ArgumentParser(description="Predict employee attrition")
    parser.add_argument("--input", help="CSV of employees to score")
    parser.add_argument("--output", help="where to save the predictions")
    args = parser.parse_args()

    df = load_data(args.input) if args.input else load_data(DATA_PATH).head()
    result = predict(df)

    columns = [c for c in ["Employee ID", TARGET, "Attrition Probability",
                           "Prediction"] if c in result.columns]
    print(result[columns].to_string(index=False))
    if args.output:
        result.to_csv(args.output, index=False)
        print("Saved to", args.output)


if __name__ == "__main__":
    main()