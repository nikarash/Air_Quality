import pandas as pd

def create_time_features(df: pd.DataFrame):
    df = df.copy()

    df["hour"] = df.index.hour
    df["day"] = df.index.day
    df["month"] = df.index.month

    return df


def create_lag_features(df: pd.DataFrame, col: str):
    df = df.copy()

    df[f"{col}_lag1"] = df[col].shift(1)
    df[f"{col}_lag24"] = df[col].shift(24)

    return df