"""Run the slow ML steps once and reuse the results (Streamlit re-runs the whole page on every click).

Every function takes `version` (the CSV's last-modified time), so editing the file and refreshing the page
reloads and retrains instead of showing stale cached results.
"""
import os

import streamlit as st

from ml import cleaned_dataset, config, data, evaluation, improvements
from ml.models import LR_NAME


def data_version():
    """The dataset file's last-modified time; it changes whenever the CSV is saved."""
    return os.path.getmtime(config.DATA_PATH)


@st.cache_data
def get_data(version):
    """Load and prepare the labelled training dataset."""
    return data.load_data(config.DATA_PATH)


@st.cache_data
def get_quality(version):
    """Missing/invalid cell counts for the data-quality note."""
    return data.data_quality(config.DATA_PATH)


@st.cache_resource(show_spinner="Training both models (about 10 seconds on first load)...")
def get_results(version):
    """Train and evaluate both baseline models."""
    return evaluation.run_experiment(get_data(version))


@st.cache_data(show_spinner=False)
def build_cleaned(version):
    """Build the cleaned dataset with the imputer the trained models use."""
    results, _, _ = get_results(version)
    imputer = results[LR_NAME]["model"].named_steps["impute"]  # fitted on the training split
    return cleaned_dataset.build_cleaned_dataset(imputer, config.DATA_PATH)


_last_saved = {"version": None}  # which data version the cleaned CSV on disk was written from


def get_cleaned(version):
    """Cleaned dataset; writes the CSV whenever the data version changes or the file is missing.

    Returns (cleaned, removed, mask, saved). `saved` is False when Windows refused to overwrite the CSV,
    usually because it is open in Excel; the app then shows a message and tries again on the next refresh.
    """
    cleaned, removed, mask = build_cleaned(version)
    if _last_saved["version"] != version or not os.path.exists(config.CLEANED_PATH):
        try:
            cleaned_dataset.save_cleaned_dataset(cleaned, config.CLEANED_PATH)
        except PermissionError:
            return cleaned, removed, mask, False
        _last_saved["version"] = version
    return cleaned, removed, mask, True


@st.cache_data(show_spinner=False)
def get_tuning(version):
    """Run GridSearchCV for both models (about a minute); cached after the first run."""
    return improvements.tune_models(get_data(version))


@st.cache_data
def get_dedup_check(version):
    """Test metrics after removing duplicate rows (robustness check)."""
    return improvements.dedup_check(get_data(version))
