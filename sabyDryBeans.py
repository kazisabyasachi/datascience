import streamlit as st
import numpy as np
import joblib
import pandas as pd

# Load saved artifacts
model = joblib.load("beans_classification_model.pkl")
scaler = joblib.load("scaler.pkl")


st.set_page_config(page_title="Beans Classification", layout="centered")

st.title("🌱 Beans Multiclass Classification App")
st.write("Predict the bean type using ML classification model")

# ---- Input Section ----
st.subheader("Enter Feature Values")

# Example feature inputs (adjust names to match your dataset)
feature_inputs = {}

feature_names = [
    'Area', 'Perimeter', 'MajorAxisLength', 'MinorAxisLength',
       'AspectRation', 'Eccentricity', 'ConvexArea', 'EquivDiameter', 'Extent',
       'Solidity', 'roundness', 'Compactness', 'ShapeFactor1', 'ShapeFactor2',
       'ShapeFactor3', 'ShapeFactor4'
]

for feature in feature_names:
    feature_inputs[feature] = st.number_input(
        feature,
        min_value=0.0,
        value=1.0
    )

# Convert input to DataFrame
input_df = pd.DataFrame([feature_inputs])

# ---- Prediction ----
if st.button("Predict Bean Class"):
    
    # Scaling
    input_scaled = scaler.transform(input_df)
        
    # Prediction
    prediction = model.predict(input_scaled)
        
    st.success(f"Predicted Bean Class: {prediction[0]}")
    
    # Prediction probabilities
    prediction_proba = model.predict_proba(input_scaled)
        
    st.subheader("Prediction Probabilities")
    prob_df = pd.DataFrame(
        prediction_proba,
        columns=model.classes_
    )
    st.dataframe(prob_df)
    st.bar_chart(prob_df.T)
