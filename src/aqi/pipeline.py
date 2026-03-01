import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler


class AQIPipeline:

    def __init__(self, filepath):
        self.filepath = filepath
        self.scaler = MinMaxScaler()

    # --------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------
    def load_data(self):

        try:
            df = pd.read_csv(self.filepath, encoding="utf-8")
        except UnicodeDecodeError:
            df = pd.read_csv(self.filepath, encoding="latin1")

        # Convert date properly
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")

        # Convert pollutant columns to numeric
        pollutant_cols = ["pm2_5", "no2", "so2", "rspm"]

        for col in pollutant_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df = df.dropna(subset=pollutant_cols)

        return df

    # --------------------------------------------------
    # BREAKPOINT CALCULATION FUNCTION
    # --------------------------------------------------
    def calculate_sub_index(self, C, breakpoints):

        for bp in breakpoints:
            if bp[0] <= C <= bp[1]:
                B_LO, B_HI, I_LO, I_HI = bp
                return ((I_HI - I_LO) / (B_HI - B_LO)) * (C - B_LO) + I_LO

        return np.nan

    # --------------------------------------------------
    # CALCULATE AQI
    # --------------------------------------------------
    def compute_aqi(self, df):

        # CPCB breakpoints (India)

        pm25_bp = [
            (0, 30, 0, 50),
            (31, 60, 51, 100),
            (61, 90, 101, 200),
            (91, 120, 201, 300),
            (121, 250, 301, 400),
            (251, 500, 401, 500)
        ]

        pm10_bp = [
            (0, 50, 0, 50),
            (51, 100, 51, 100),
            (101, 250, 101, 200),
            (251, 350, 201, 300),
            (351, 430, 301, 400),
            (431, 600, 401, 500)
        ]

        no2_bp = [
            (0, 40, 0, 50),
            (41, 80, 51, 100),
            (81, 180, 101, 200),
            (181, 280, 201, 300),
            (281, 400, 301, 400),
            (401, 500, 401, 500)
        ]

        so2_bp = [
            (0, 40, 0, 50),
            (41, 80, 51, 100),
            (81, 380, 101, 200),
            (381, 800, 201, 300),
            (801, 1600, 301, 400),
            (1601, 2000, 401, 500)
        ]

        aqi_values = []

        for _, row in df.iterrows():

            pm25 = self.calculate_sub_index(row["pm2_5"], pm25_bp)
            pm10 = self.calculate_sub_index(row["rspm"], pm10_bp)
            no2 = self.calculate_sub_index(row["no2"], no2_bp)
            so2 = self.calculate_sub_index(row["so2"], so2_bp)

            pollutants = [pm25, pm10, no2, so2]
            pollutants = [p for p in pollutants if not np.isnan(p)]

            if pollutants:
                aqi_values.append(max(pollutants))
            else:
                aqi_values.append(np.nan)

        df["AQI"] = aqi_values

        df = df.dropna(subset=["AQI"])

        return df

    # --------------------------------------------------
    # PREPROCESS FOR LSTM
    # --------------------------------------------------
    def preprocess(self, df):

        aqi_values = df["AQI"].values.reshape(-1, 1)
        scaled = self.scaler.fit_transform(aqi_values)

        return scaled

    # --------------------------------------------------
    # CREATE SEQUENCES
    # --------------------------------------------------
    def create_sequences(self, data, seq_length=7):

        X, y = [], []

        for i in range(len(data) - seq_length):
            X.append(data[i:i+seq_length])
            y.append(data[i+seq_length])

        return np.array(X), np.array(y)
    
    # --------------------------------------------------
    # AQI CATEGORY CLASSIFICATION
    # --------------------------------------------------

    def categorize_aqi(self, df):

        def category(aqi):

            if aqi <= 50:
                return "Good"
            elif aqi <= 100:
                return "Satisfactory"
            elif aqi <= 200:
                return "Moderate"
            elif aqi <= 300:
                return "Poor"
            elif aqi <= 400:
                return "Very Poor"
            else:
                return "Severe"

        df["AQI_Category"] = df["AQI"].apply(category)

        return df