import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.metrics import mean_squared_error, mean_absolute_error
from src.utils import save_model
from src.config import MODEL_PATHS
import joblib

def train_aqi_model(X, y, pipeline):

    split = int(0.8 * len(X))

    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = Sequential()
    model.add(LSTM(64, input_shape=(X.shape[1], 1)))
    model.add(Dense(1))

    model.compile(optimizer="adam", loss="mse")

    model.fit(X_train, y_train,
              epochs=20,
              batch_size=16,
              validation_data=(X_test, y_test),
              verbose=1)
    # Save model
    save_model(model, MODEL_PATHS["aqi_lstm"])

    # ✅ SAVE SCALER
    joblib.dump(pipeline.scaler, "models/aqi_scaler.pkl")
    # -----------------------------
    # Evaluation
    # -----------------------------
    y_pred = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)

    print("\nAQI LSTM Evaluation")
    print("RMSE:", rmse)
    print("MAE:", mae)

    plt.figure(figsize=(10,4))
    plt.plot(y_test[:200], label="Actual")
    plt.plot(y_pred[:200], label="Predicted")
    plt.legend()
    plt.title("AQI Forecast (First 200 Points)")
    plt.show()

    save_model(model, MODEL_PATHS["aqi_lstm"])

    return model