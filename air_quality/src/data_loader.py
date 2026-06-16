import pandas as pd

def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep=';', decimal=',')
    
    # drop unnamed columns
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
    
    return df