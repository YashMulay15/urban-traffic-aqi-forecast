import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

class TrafficPipeline:

    def __init__(self, filepath):
        self.filepath = filepath
        self.scaler = MinMaxScaler()

    def load_data(self):
        df = pd.read_csv(self.filepath)
        df["date_time"] = pd.to_datetime(df["date_time"])
        df = df.sort_values("date_time")
        return df
    
    def preprocess(self, df):

        traffic = df["traffic_volume"].values.reshape(-1, 1)

        traffic_scaled = self.scaler.fit_transform(traffic)

        return traffic_scaled
    
    def create_sequences(self, data, seq_length = 24):
        X, y = [], []

        for i in range(len(data) - seq_length):
            X.append(data[i:i+seq_length])
            y.append(data[i+seq_length])

        return np.array(X), np.array(y)
    
    