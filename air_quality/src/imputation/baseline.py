import pandas as pd

def linear_interpolation(df: pd.DataFrame, col: str):
    df = df.copy()
    df[col] = df[col].interpolate(method='linear')
    return df


def time_interpolation(df: pd.DataFrame, col: str):
    df = df.copy()
    df[col] = df[col].interpolate(method='time')
    return df


def rolling_mean_imputation(df: pd.DataFrame, col: str, window=3):
    df = df.copy()
    df[col] = df[col].fillna(df[col].rolling(window).mean())
    return df