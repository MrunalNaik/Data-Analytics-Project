"""Tab 4: recommended model, limitations and future work (numbers are filled in from the results)."""
import streamlit as st

from ml.models import BOOST_NAME, LR_NAME


def render(results):
    """Draw the Conclusion tab."""
    lr, cb = results[LR_NAME]["metrics"], results[BOOST_NAME]["metrics"]
    lr_fn, cb_fn = results[LR_NAME]["cm"][1, 0], results[BOOST_NAME]["cm"][1, 0]
    st.subheader(f"Recommended model: {BOOST_NAME}")
    st.markdown(f"""
- **Higher phishing recall:** {cb['Recall']:.3f} vs {lr['Recall']:.3f}, so it misses **{cb_fn}** phishing sites in
  the test set compared with **{lr_fn}** for Logistic Regression. It also leads on precision ({cb['Precision']:.3f} vs
  {lr['Precision']:.3f}), F1 ({cb['F1']:.3f} vs {lr['F1']:.3f}) and AUC ({cb['AUC']:.3f} vs {lr['AUC']:.3f}).
- **Why boosting wins:** the features interact (for example, a missing SSL certificate matters more on a young
  domain). Trees capture these combinations; a linear model can only add up the effect of each feature.
- **Logistic Regression is still useful** as a fast, transparent baseline: its signed coefficients explain *why* a
  site looks suspicious, and it trains in a fraction of the time.
- **Threshold:** lowering the decision threshold below 0.5 trades a few false alarms for even higher recall
  (see the slider in Dashboard 2).

**Limitations**
- The dataset is old (features from the mid-2010s); phishing techniques have changed, and attackers adapt to known detectors.
- Features are pre-computed. Several of them (page content, WHOIS age, traffic rank, Google index) need page
  downloads or external lookups, so this model cannot score a raw URL on its own.
- About 42% of rows are exact duplicates once the id is removed. A check on de-duplicated data gives almost the same results.

**Future work**
- Compare with XGBoost or LightGBM.
- Build a real feature extractor that computes these 30 features from a live URL.
- Package the model as a browser extension that warns users in real time.
""")
