import streamlit as st
import pandas as pd
import joblib
from src.utils import load_saved_model
from src.config import MODEL_PATHS

# -------------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------------
st.title("🚗 Vehicle CO₂ Emission Predictor")

st.markdown("""
Provide vehicle specifications to estimate CO₂ emissions (g/km).
""")

# -------------------------------------------------------
# LOAD MODEL + PREPROCESSING ARTIFACTS
# -------------------------------------------------------
model = load_saved_model(MODEL_PATHS["emission_rf"])
scaler = joblib.load("models/emission_scaler.pkl")
feature_columns = joblib.load("models/emission_features.pkl")

# -------------------------------------------------------
# SIDEBAR INPUTS
# -------------------------------------------------------
st.sidebar.header("Vehicle Specifications")

engine_size = st.sidebar.number_input(
    "Engine Size (L)",
    min_value=0.5,
    max_value=10.0,
    value=2.0,
    step=0.1
)

cylinders = st.sidebar.number_input(
    "Cylinders",
    min_value=2,
    max_value=16,
    value=4
)

fuel_consumption = st.sidebar.number_input(
    "Fuel Consumption Comb (L/100 km)",
    min_value=1.0,
    max_value=30.0,
    value=8.0,
    step=0.1
)

fuel_type = st.sidebar.selectbox(
    "Fuel Type",
    ["Petrol", "Diesel", "Hybrid"]
)

transmission = st.sidebar.selectbox(
    "Transmission",
    ["Automatic", "Manual"]
)

# -------------------------------------------------------
# PREDICTION LOGIC
# -------------------------------------------------------
if st.sidebar.button("Predict Emission"):

    # Create DataFrame
    input_data = pd.DataFrame({
        "Engine Size(L)": [engine_size],
        "Cylinders": [cylinders],
        "Fuel Consumption Comb (L/100 km)": [fuel_consumption],
        "Fuel Type": [fuel_type],
        "Transmission": [transmission]
    })

    # One-hot encode
    input_data = pd.get_dummies(input_data)

    # Ensure same feature order as training
    input_data = input_data.reindex(columns=feature_columns, fill_value=0)

    # Scale
    input_scaled = scaler.transform(input_data)

    # Predict
    prediction = model.predict(input_scaled)[0]

    # ---------------------------------------------------
    # DISPLAY RESULT
    # ---------------------------------------------------
    st.subheader("Prediction Result")

    st.success(f"Predicted CO₂ Emission: {prediction:.2f} g/km")

    # Emission classification
    if prediction < 150:
        st.info("🌿 Low Emission Vehicle (Environment Friendly)")
    elif prediction < 300:
        st.warning("⚠ Moderate Emission Vehicle")
    else:
        st.error("🚨 High Emission Vehicle")

    # Extra insight
    st.markdown("""
    ### Interpretation
    - Lower CO₂ values indicate better fuel efficiency.
    - High emissions contribute significantly to urban air pollution.
    """)