"""Data loading and preprocessing for the Employee Attrition ANN."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "Employee Attrition.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "ann_model.keras"
PREPROCESSOR_PATH = MODEL_DIR / "scaler.pkl"

TARGET = "Attrition"
DROP_COLUMNS = ["Employee ID"]  # identifier only, no predictive value
TARGET_MAP = {"left": 1, "yes": 1, "1": 1, "stayed": 0, "no": 0, "0": 0}


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    return df


def clean_data(df):
    """Remove duplicates, rows without a target and irrelevant columns."""
    df = df.drop_duplicates()
    df = df.dropna(subset=[TARGET])
    return df.drop(columns=DROP_COLUMNS, errors="ignore")


def split_features_target(df):
    X = df.drop(columns=[TARGET])
    labels = df[TARGET].astype(str).str.strip().str.lower()
    y = labels.map(TARGET_MAP)
    if y.isna().any():
        raise ValueError(f"Unknown target values: {labels[y.isna()].unique()}")
    return X, y.astype(int)


def build_preprocessor(X):
    """Median + scaling for numbers, mode + one-hot for categories."""
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(drop="if_binary", handle_unknown="ignore",
                                  sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric_pipeline, numeric),
        ("cat", categorical_pipeline, categorical),
    ])


def prepare_data(path=DATA_PATH, test_size=0.2, random_state=42):
    """Full pipeline. Fitted on training data only, to avoid data leakage."""
    X, y = split_features_target(clean_data(load_data(path)))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y)

    preprocessor = build_preprocessor(X_train)
    X_train = preprocessor.fit_transform(X_train).astype("float32")
    X_test = preprocessor.transform(X_test).astype("float32")

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    return X_train, X_test, y_train.to_numpy(), y_test.to_numpy(), preprocessor


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, _ = prepare_data()
    print("Train:", X_train.shape, "Test:", X_test.shape)
    print("Attrition rate (train):", round(y_train.mean(), 3))