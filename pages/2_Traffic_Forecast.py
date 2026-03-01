import streamlit as st
import matplotlib.pyplot as plt
from src.prediction_service import predict_traffic

st.title("🚦 Traffic Volume Forecast")

st.markdown("Enter last 24 hours traffic volume (vehicles/hour)")

traffic_values = []

for i in range(24):
    val = st.number_input(
        f"Hour {i+1}",
        min_value=0,
        max_value=20000,
        value=2000,
        step=50
    )
    traffic_values.append(val)

if st.button("Predict Next Hour Traffic"):

    prediction = predict_traffic(traffic_values)

    st.success(f"Predicted Traffic: {int(prediction)} vehicles/hour")

    # Visualization
    fig, ax = plt.subplots(figsize=(10,4))
    ax.plot(range(24), traffic_values, label="Last 24 Hours")
    ax.scatter(24, prediction, color="red", label="Prediction")
    ax.set_xlabel("Hour")
    ax.set_ylabel("Traffic Volume")
    ax.legend()
    ax.set_title("Traffic Forecast")
    st.pyplot(fig)