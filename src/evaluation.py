from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, root_mean_squared_error
import numpy as np


def evaluate_model(y_true, y_pred):

    mae= mean_absolute_error(y_true, y_pred)
    mse= mean_squared_error(y_true, y_pred)
    rmse= float(np.sqrt(mse))
    r2= r2_score(y_true, y_pred)

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2 Score": r2
    }