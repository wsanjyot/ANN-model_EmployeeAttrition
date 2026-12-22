"""Streamlit app for Employee Attrition prediction.  Run: streamlit run app.py"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent / "src"))

from prediction import load_artifacts  # loads the model and preprocessor
from preprocessing import load_data

st.set_page_config(page_title="Employee Attrition Prediction")


@st.cache_resource
def get_artifacts():
    return load_artifacts()


@st.cache_data
def get_data():
    return load_data()


st.title("Employee Attrition Prediction")
st.write("Enter an employee's details to predict whether they are likely to "
         "leave the company, using a trained Artificial Neural Network.")

model, preprocessor = get_artifacts()
data = get_data()

# Column names and categories exactly as used during training
columns = {name: cols for name, _, cols in preprocessor.transformers_}
encoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]
options = {col: [v for v in values if pd.notna(v)]
           for col, values in zip(columns["cat"], encoder.categories_)}

values = {}
left, right = st.columns(2)
for i, col in enumerate(preprocessor.feature_names_in_):
    with left if i % 2 == 0 else right:
        if col in options:
            values[col] = st.selectbox(col, options[col])
        else:
            series = data[col].dropna()
            cast = int if (series % 1 == 0).all() else float
            values[col] = st.number_input(col, min_value=cast(0),
                                          value=cast(series.median()))

if st.button("Predict", type="primary"):
    row = pd.DataFrame([values])[list(preprocessor.feature_names_in_)]
    X = preprocessor.transform(row).astype("float32")
    probability = float(model.predict(X, verbose=0)[0][0])

    if probability >= 0.5:
        st.error("Prediction: the employee is likely to LEAVE")
    else:
        st.success("Prediction: the employee is likely to STAY")
    st.metric("Attrition probability", f"{probability:.1%}")