import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error


def evaluate_imputation(true, pred):
    mask = ~np.isnan(true)

    mae = mean_absolute_error(true[mask], pred[mask])
    rmse = np.sqrt(mean_squared_error(true[mask], pred[mask]))

    return {"MAE": mae, "RMSE": rmse}