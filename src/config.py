import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATHS = {
    "emission" : os.path.join(BASE_DIR, "data", "CO2 Emissions_Canada.csv"),
    "traffic" : os.path.join(BASE_DIR, "data", "Metro_Interstate_Traffic_Volume.csv"),
    "aqi": os.path.join(BASE_DIR, "data", "data.csv")
}

MODEL_PATHS = {
    "emission_rf" : os.path.join(BASE_DIR, "models", "emission_rf.pkl"),
    "aqi_lstm": os.path.join(BASE_DIR, "models", "aqi_lstm.keras"),
    "traffic_lstm": os.path.join(BASE_DIR, "models", "traffic_lstm.keras")
}