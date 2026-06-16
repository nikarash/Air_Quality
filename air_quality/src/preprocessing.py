import pandas as pd
import numpy as np

def clean_invalid_values(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    
    # dataset uses -200 as missing indicator
    df.replace(-200, np.nan, inplace=True)
    
    return df


def create_datetime(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    
    df["DateTime"] = pd.to_datetime(
        df["Date"] + " " + df["Time"],
        format="%d/%m/%Y %H.%M.%S"
    )
    
    df = df.sort_values("DateTime")
    df.set_index("DateTime", inplace=True)
    
    df.drop(columns=["Date", "Time"], inplace=True)
    
    return df


def basic_preprocessing(df: pd.DataFrame) -> pd.DataFrame:
    df = clean_invalid_values(df)
    df = create_datetime(df)
    return df