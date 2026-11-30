"""Cleaned dataset tab: the preprocessed data the models actually use, what was fixed, and the saved CSV."""
import numpy as np
import streamlit as st

from ml import config

MAX_STYLED_ROWS = 500  # highlighting very many cells is slow in the browser
FILLED_STYLE = "background-color: rgba(250, 178, 25, 0.35); font-weight: bold"


def render(cleaned, removed, mask, quality, saved):
    """Draw the Cleaned dataset tab."""
    show_summary(cleaned, quality, saved)
    show_fixed_rows(cleaned, mask)
    show_removed_rows(removed)
    show_full_table(cleaned)


def show_summary(cleaned, quality, saved):
    """What the cleaning steps are, the counts, and where the CSV is saved."""
    st.subheader("Cleaned dataset used by the models")
    st.markdown(
        "**Cleaning steps:** "
        "① blank cells, text and values other than -1/0/1 are marked as missing · "
        "② rows whose `Result` is missing or invalid are removed (the correct answer is unknown) · "
        "③ missing feature cells are filled with the column's most common value, learned from the training data · "
        "④ `Result` becomes `Phishing` (1 = phishing, 0 = legitimate). "
        "`key` is kept only so you can find a row; it is not used by the models.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows in original file", f"{quality['rows_in_file']:,}")
    c2.metric("Rows removed", quality["rows_dropped"])
    c3.metric("Cells filled", quality["missing_cells"])
    c4.metric("Rows used", f"{len(cleaned):,}")
    if saved:
        st.success(f"Saved to `{config.CLEANED_PATH}` in the project folder. The same file is overwritten every "
                   "time the data is processed, so there is only ever one cleaned copy. The original file is never "
                   "changed.")
    else:
        st.warning(f"**Could not update `{config.CLEANED_PATH}`:** Windows blocked the write, usually because the "
                   "file is open in Excel. Close it there and refresh this page to save it. Everything shown on "
                   "this page is already up to date, and the download button below works now.")
    st.download_button("Download cleaned CSV", cleaned.to_csv(index=False).encode("utf-8"),
                       file_name=config.CLEANED_PATH, mime="text/csv")


def show_fixed_rows(cleaned, mask):
    """Rows where at least one cell was filled, with the filled cells highlighted."""
    fixed = mask.any(axis=1)
    if not fixed.any():
        st.info("No cells needed fixing: every feature value in the file is -1, 0 or 1.")
        return
    st.subheader(f"Rows that were fixed ({int(fixed.sum())})")
    st.caption("Highlighted cells were missing or invalid and have been filled. The `Changes` column shows the "
               "original content and the value used.")
    fixed_cols = list(mask.columns[mask.any()])  # only the columns where something was filled
    rows = cleaned[fixed].head(MAX_STYLED_ROWS)
    row_mask = mask.loc[fixed, fixed_cols].head(MAX_STYLED_ROWS)
    styled = rows[["key", "Changes", *fixed_cols, config.TARGET]].style.apply(
        lambda part: np.where(row_mask[part.columns], FILLED_STYLE, ""), axis=None, subset=fixed_cols)
    st.dataframe(styled, hide_index=True)
    if fixed.sum() > MAX_STYLED_ROWS:
        st.caption(f"Showing the first {MAX_STYLED_ROWS} fixed rows. All of them are in the full table and the CSV.")


def show_removed_rows(removed):
    """Rows dropped because their label was missing or invalid."""
    if removed.empty:
        return
    st.subheader(f"Rows removed ({len(removed)})")
    st.dataframe(removed, hide_index=True)


def show_full_table(cleaned):
    """Every row of the cleaned dataset, exactly as saved in the CSV."""
    st.subheader("Full cleaned dataset")
    st.dataframe(cleaned, hide_index=True, height=400)
