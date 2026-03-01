import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

class EmissionPipeline:

    def __init__(self, filepath):
        self.filepath = filepath
        self.scaler = StandardScaler()

    def load_data(self):
        df = pd.read_csv(self.filepath)
        df = df.dropna()
        return df
    
    def preprocess(self, df):

        y = df["CO2 Emissions(g/km)"]
        X = df.drop("CO2 Emissions(g/km)", axis=1)

        X = pd.get_dummies(X, drop_first=True)

        # SAVE FEATURE COLUMNS
        self.feature_columns = X.columns

        X_scaled = self.scaler.fit_transform(X)

        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42
        )

        return X_train, X_test, y_train, y_test

    