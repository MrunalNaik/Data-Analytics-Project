"""Phases 2-3: read the CSV, clean it, handle missing data, and split it into training and test sets."""
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from ml import config


def read_clean_raw(source=config.DATA_PATH):
    """Read the CSV, drop `key`, and turn blank, non-numeric or out-of-range cells into NaN (missing)."""
    raw = pd.read_csv(source).drop(columns=["key"])  # `key` is a row id, not a feature
    raw = raw.apply(pd.to_numeric, errors="coerce")  # text such as "abc" becomes NaN
    features = raw.columns.drop("Result")
    raw[features] = raw[features].where(raw[features].isin(config.VALID_FEATURE_VALUES))
    raw["Result"] = raw["Result"].where(raw["Result"].isin(config.VALID_RESULT_VALUES))
    return raw


def load_data(source=config.DATA_PATH):
    """Return the 30 coded features (-1/0/1, NaN where missing) plus `Phishing` (1 = phishing, 0 = legitimate).

    Rows without a valid `Result` are removed: a site with an unknown answer can be neither learned from nor
    scored. Missing feature cells are kept here and filled inside each model's pipeline (see models.py).
    """
    raw = read_clean_raw(source)
    df = raw.dropna(subset=["Result"]).copy()
    df[config.TARGET] = (df["Result"] == -1).astype(int)  # in this dataset Result -1 = phishing, 1 = legitimate
    return df.drop(columns=["Result"]).reset_index(drop=True)


def data_quality(source=config.DATA_PATH):
    """Count missing/invalid cells per feature and rows dropped for a missing/invalid label."""
    raw = read_clean_raw(source)
    missing = raw.drop(columns=["Result"]).isna().sum()
    return dict(rows_in_file=len(raw), rows_dropped=int(raw["Result"].isna().sum()),
                missing_cells=int(missing.sum()), missing_by_feature=missing[missing > 0].to_dict())


def split_data(df):
    """Stratified 80/20 train/test split with the fixed seed. Returns X_train, X_test, y_train, y_test."""
    X, y = df.drop(columns=[config.TARGET]), df[config.TARGET]
    return train_test_split(X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.SEED)


def cv_splitter():
    """Stratified K-fold splitter shared by cross-validation and grid search."""
    return StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=config.SEED)
