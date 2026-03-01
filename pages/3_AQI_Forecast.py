import streamlit as st
import matplotlib.pyplot as plt
from src.prediction_service import predict_aqi, categorize_aqi

st.title("🌫 AQI Forecast")

st.markdown("Enter last 7 days AQI values")

aqi_values = []

for i in range(7):
    val = st.number_input(
        f"Day {i+1}",
        min_value=0,
        max_value=500,
        value=100,
        step=5
    )
    aqi_values.append(val)

if st.button("Predict Next Day AQI"):

    prediction = predict_aqi(aqi_values)
    category = categorize_aqi(prediction)

    st.success(f"Predicted AQI: {prediction:.2f}")
    st.info(f"AQI Category: {category}")

    fig, ax = plt.subplots(figsize=(10,4))
    ax.plot(range(7), aqi_values, label="Last 7 Days")
    ax.scatter(7, prediction, color="red", label="Prediction")
    ax.set_xlabel("Day")
    ax.set_ylabel("AQI")
    ax.legend()
    ax.set_title("AQI Forecast")
    st.pyplot(fig)