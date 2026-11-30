"""Build and save the cleaned dataset: exactly what the models see after cleaning and filling missing values."""
import pandas as pd

from ml import config
from ml.data import read_clean_raw


def build_cleaned_dataset(imputer, source=config.DATA_PATH):
    """Return (cleaned, removed, filled_mask).

    cleaned:     one row per usable website: `key` (for reference only, never a model input), the 30 features
                 with missing/invalid cells filled by `imputer`, the `Phishing` label (1/0), and a `Changes`
                 column describing each fix. `imputer` is the one fitted on the training split, so the filled
                 values are exactly the ones the models use.
    removed:     rows dropped because their `Result` label was missing or invalid.
    filled_mask: True where a feature cell in `cleaned` was filled.
    """
    original = pd.read_csv(source, dtype=str, keep_default_na=False)  # the cells exactly as typed in the file
    raw = read_clean_raw(source)                                      # same rows, invalid cells turned into NaN
    features = raw.columns.drop("Result")
    usable = raw["Result"].notna()
    mask = raw[features].isna()

    filled = imputer.transform(raw[features]).astype(int)
    filled.index = raw.index
    changes = pd.Series("", index=raw.index)
    for i in mask.index[mask.any(axis=1)]:
        changes[i] = "; ".join(f"{col}: {describe(original.at[i, col])} -> {filled.at[i, col]}"
                               for col in features[mask.loc[i].to_numpy()])

    cleaned = pd.concat([original[["key"]], filled], axis=1)
    cleaned[config.TARGET] = (raw["Result"] == -1).astype(int)  # Result -1 = phishing -> 1, Result 1 -> 0
    cleaned["Changes"] = changes

    removed = original.loc[~usable, ["key", "Result"]]
    removed = removed.assign(Reason=[f"Result is {describe(v)}, not -1 or 1" for v in removed["Result"]])
    return (cleaned[usable].reset_index(drop=True), removed.reset_index(drop=True),
            mask[usable].reset_index(drop=True))


def describe(text):
    """Show a cell's original content readably: blank cells as '(blank)', anything else in quotes."""
    return "(blank)" if text.strip() == "" else f"'{text}'"


def save_cleaned_dataset(cleaned, path=config.CLEANED_PATH):
    """Write the cleaned dataset, replacing the previous file (same name every time, so no copies pile up)."""
    cleaned.to_csv(path, index=False)
    return path
