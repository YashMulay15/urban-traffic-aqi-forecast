from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
import numpy as np
from src.utils import save_model
from src.config import MODEL_PATHS
import joblib


def train_emission_model(X_train, y_train, X_test, y_test, pipeline):

    model = RandomForestRegressor(n_estimators=300, random_state=42)
    model.fit(X_train, y_train)

    # Save model
    save_model(model, MODEL_PATHS["emission_rf"])

    # Save scaler
    joblib.dump(pipeline.scaler, "models/emission_scaler.pkl")

    # Save feature columns
    joblib.dump(pipeline.feature_columns, "models/emission_features.pkl")

    return model
