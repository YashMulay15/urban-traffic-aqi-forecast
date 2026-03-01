import numpy as np
import pandas as pd
import joblib
from src.utils import load_saved_model
from src.config import MODEL_PATHS

# ---------------------------------------------------
# LOAD MODELS + SCALERS (Loaded once)
# ---------------------------------------------------

traffic_model = load_saved_model(MODEL_PATHS["traffic_lstm"])
aqi_model = load_saved_model(MODEL_PATHS["aqi_lstm"])

traffic_scaler = joblib.load("models/traffic_scaler.pkl")
aqi_scaler = joblib.load("models/aqi_scaler.pkl")


# ===================================================
# TRAFFIC PREDICTION
# ===================================================

def predict_traffic(raw_input_list):
    """
    raw_input_list: list of last 24 real traffic values (vehicles/hour)
    Returns: next hour prediction (real value)
    """

    # 1️⃣ Convert to DataFrame
    input_array = np.array(raw_input_list).reshape(-1, 1)

    # 2️⃣ Apply scaler
    scaled_input = traffic_scaler.transform(input_array)

    # 3️⃣ Reshape for LSTM
    model_input = scaled_input.reshape(1, 24, 1)

    # 4️⃣ Predict
    prediction_scaled = traffic_model.predict(model_input)[0][0]

    # 5️⃣ Inverse transform
    prediction_real = traffic_scaler.inverse_transform(
        [[prediction_scaled]]
    )[0][0]

    return float(prediction_real)


# ===================================================
# AQI PREDICTION
# ===================================================

def predict_aqi(raw_input_list):
    """
    raw_input_list: list of last 7 real AQI values
    Returns: next day AQI (real value)
    """

    # 1️⃣ Convert
    input_array = np.array(raw_input_list).reshape(-1, 1)

    # 2️⃣ Scale
    scaled_input = aqi_scaler.transform(input_array)

    # 3️⃣ Reshape
    model_input = scaled_input.reshape(1, 7, 1)

    # 4️⃣ Predict
    prediction_scaled = aqi_model.predict(model_input)[0][0]

    # 5️⃣ Inverse scale
    prediction_real = aqi_scaler.inverse_transform(
        [[prediction_scaled]]
    )[0][0]

    return float(prediction_real)


# ===================================================
# AQI CATEGORY
# ===================================================

def categorize_aqi(aqi_value):

    if aqi_value <= 50:
        return "Good"
    elif aqi_value <= 100:
        return "Satisfactory"
    elif aqi_value <= 200:
        return "Moderate"
    elif aqi_value <= 300:
        return "Poor"
    elif aqi_value <= 400:
        return "Very Poor"
    else:
        return "Severe"