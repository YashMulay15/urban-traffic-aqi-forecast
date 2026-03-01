import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def evaluate_emission_model(model, X_test, y_test):

    y_pred = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("\nEmission Model Evaluation")
    print("RMSE:", rmse)
    print("MAE:", mae)
    print("R2 Score:", r2)

    # plot 1: Actual vs Predicted

    plt.figure(figsize=(6,6))
    plt.scatter(y_test, y_pred, alpha= 0.5)
    plt.xlabel("Actual CO2")
    plt.ylabel("Predicted CO2")
    plt.title("Actual vs Predicted CO2")
    plt.plot([y_test.min(), y_test.max()],
             [y_test.min(), y_test.max()],
             'r--')
    plt.show()


    #plot 2: Residual Plot

    residuals = y_test - y_pred
    plt.figure(figsize=(6,4))
    plt.scatter(y_pred, residuals, alpha=0.5)
    plt.axhline(0, color='red')
    plt.xlabel("Predicted")
    plt.ylabel("Residuals")
    plt.title("Residual Plot")
    plt.show()

    return rmse, mae, r2