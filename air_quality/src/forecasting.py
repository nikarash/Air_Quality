import numpy as np
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt


def create_supervised_data(df, target, lag=24):

    data = df[[target]].copy()

    for i in range(1, lag + 1):
        data[f"lag_{i}"] = data[target].shift(i)

    data.dropna(inplace=True)

    return data


def train_forecasting_model(train_df):

    X = train_df.drop(columns=["CO(GT)"])
    y = train_df["CO(GT)"]

    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42
    )

    model.fit(X, y)

    return model


def forecast_next_steps(model, last_window, steps=24):

    import pandas as pd

    window = list(last_window)

    predictions = []

    feature_names = [
        f"lag_{i}" for i in range(1, 25)
    ]

    for _ in range(steps):

        x = pd.DataFrame(
            [window[-24:]],
            columns=feature_names
        )

        pred = model.predict(x)[0]

        predictions.append(pred)

        window.append(pred)

    return predictions


def plot_forecast(history, forecast):

    plt.figure(figsize=(12, 6))

    plt.plot(history, label="History")
    plt.plot(
        range(len(history), len(history)+len(forecast)),
        forecast,
        label="Forecast"
    )

    plt.legend()
    plt.show()


def run_forecasting_pipeline(
        df,
        target="CO(GT)",
        lag=24,
        steps=24):

    supervised_df = create_supervised_data(
        df,
        target,
        lag
    )

    train_size = int(len(supervised_df) * 0.8)

    train_df = supervised_df[:train_size]

    model = train_forecasting_model(train_df)

    last_window = (
        df[target]
        .dropna()
        .values[-lag:]
    )

    forecast = forecast_next_steps(
        model,
        last_window,
        steps
    )

    history = (
        df[target]
        .dropna()
        .values[-200:]
    )

    plot_forecast(history, forecast)

    return forecast