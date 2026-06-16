import pandas as pd
import matplotlib.pyplot as plt

def missing_ratio(df: pd.DataFrame):
    return df.isnull().mean().sort_values(ascending=False)


def plot_missing_ratio(df: pd.DataFrame):
    ratio = missing_ratio(df)
    
    plt.figure(figsize=(10,5))
    ratio.plot(kind='bar')
    plt.title("Missing Value Ratio per Column")
    plt.show()


def temporal_missing_pattern(df: pd.DataFrame, col: str):
    plt.figure(figsize=(12,4))
    df[col].isna().astype(int).plot()
    plt.title(f"Temporal Missing Pattern: {col}")
    plt.show()