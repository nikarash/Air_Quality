import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

FEATURES = ["NOx(GT)", "NO2(GT)", "T", "RH", "AH"]


def train_ml_imputer(df: pd.DataFrame, target: str, model="rf"):
    train_df = df[df[target].notna()].dropna(subset=FEATURES)

    X = train_df[FEATURES]
    y = train_df[target]

    if model == "rf":
        reg = RandomForestRegressor(n_estimators=100, random_state=42)
    else:
        reg = LinearRegression()

    reg.fit(X, y)
    return reg


def impute_ml(df: pd.DataFrame, model, target: str):
    df = df.copy()

    missing_idx = df[df[target].isna()].index

    pred = model.predict(df.loc[missing_idx, FEATURES])

    df.loc[missing_idx, target] = pred
    return df