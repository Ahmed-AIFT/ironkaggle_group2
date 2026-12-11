import pandas as pd

def add_date_features(df):
    df['date'] = pd.to_datetime(df['date'], format="mixed", dayfirst=True)
    date_col = 'date'

    df = df.copy()
    df[f'{date_col}_year'] = df[date_col].dt.year
    df[f'{date_col}_month'] = df[date_col].dt.month
    df[f'{date_col}_day'] = df[date_col].dt.day
    return df.drop(columns=[date_col])

def create_dummies(df, column):
    return pd.get_dummies(df, columns=[column], drop_first=True, dtype=int)

def drop_closed_store_rows(X, y):
    open_mask = X['open'] == 1
    return X.loc[open_mask].copy(), y.loc[open_mask].copy()

def drop_columns(df, column):
    return df.drop(columns=column)