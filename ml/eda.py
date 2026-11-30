"""Exploratory data analysis (EDA): the numbers behind the Dashboard 1 charts."""
import pandas as pd

from ml import config


def phishing_rate_by_value(df):
    """Per feature and coded value (-1/0/1): % of sites that are phishing, and row count."""
    rows = []
    for col in df.columns.drop(config.TARGET):
        for val, g in df.groupby(col)[config.TARGET]:
            rows.append(dict(Feature=col, Value=int(val), PhishingRate=g.mean() * 100, Count=len(g)))
    return pd.DataFrame(rows)


def top_features(df, n=10):
    """The `n` features most correlated (absolute Pearson) with the phishing label."""
    corr = df.corr()[config.TARGET].drop(config.TARGET).abs()
    return corr.sort_values(ascending=False).head(n).index.tolist()
