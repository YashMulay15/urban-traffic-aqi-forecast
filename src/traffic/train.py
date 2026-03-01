import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.metrics import mean_squared_error, mean_absolute_error
from src.utils import save_model
from src.config import MODEL_PATHS
import joblib

def train_traffic_model(X, y, pipeline):

    split = int(0.8 * len(X))

    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = Sequential()
    model.add(LSTM(64, return_sequences=True,
                   input_shape=(X.shape[1], 1)))
    model.add(Dropout(0.2))
    model.add(LSTM(32))
    model.add(Dense(1))

    model.compile(optimizer="adam", loss="mse")

    model.fit(X_train, y_train,
              epochs=15,
              batch_size=32,
              validation_data=(X_test, y_test),
              verbose=1)

    save_model(model, MODEL_PATHS["traffic_lstm"])

    # SAVE SCALER
    joblib.dump(pipeline.scaler, "models/traffic_scaler.pkl")

    # -----------------------------
    # Evaluation
    # -----------------------------
    y_pred = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)

    print("\nTraffic LSTM Evaluation")
    print("RMSE:", rmse)
    print("MAE:", mae)

    # Plot
    plt.figure(figsize=(10,4))
    plt.plot(y_test[:200], label="Actual")
    plt.plot(y_pred[:200], label="Predicted")
    plt.legend()
    plt.title("Traffic Forecast (First 200 Points)")
    plt.show()

    save_model(model, MODEL_PATHS["traffic_lstm"])

    return model