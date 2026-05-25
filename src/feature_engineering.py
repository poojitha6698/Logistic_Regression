import pandas as pd


def feature_engineering(df):

    X = df.drop('deposit', axis=1)
    y = df['deposit']

    return X, y