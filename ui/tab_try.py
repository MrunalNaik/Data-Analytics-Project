"""Tab 3: pick a random website from the test set and show each model's prediction."""
import numpy as np
import streamlit as st

from ml import evaluation
from ui.charts import CLASS_LABELS


def render(X_te, y_te, results):
    """Draw the Try-a-website tab."""
    st.write("Pick a random site from the **held-out test split** (never seen during training) and compare "
             "each model's verdict with the true label.")
    # session_state remembers the picked site, so it doesn't change when something else on the page is clicked
    if st.button("Pick a random test site", type="primary") or "example_seed" not in st.session_state:
        st.session_state["example_seed"] = int(np.random.default_rng().integers(1_000_000_000))
    rng = np.random.default_rng(st.session_state["example_seed"])
    row, truth, probs = evaluation.random_test_example(X_te, y_te, results, rng)

    st.markdown(f"**True label:** {CLASS_LABELS[truth]}")
    for col, (name, p) in zip(st.columns(len(probs)), probs.items()):
        predicted = int(p >= 0.5)
        correct = predicted == truth
        col.metric(name, CLASS_LABELS[predicted], f"{'correct' if correct else 'wrong'} · P(phishing) = {p:.1%}",
                   delta_color="normal" if correct else "inverse", delta_arrow="off")
    st.dataframe(row.T.rename(columns=lambda _: "Value"), width=420)
