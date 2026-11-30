"""Colours and small chart helpers shared by every tab."""
import plotly.express as px
import streamlit as st

from ml.models import BOOST_NAME, LR_NAME

# Validated colors: models = blue/orange, classes = violet/aqua (aqua needs visible labels, which every chart has).
MODEL_COLORS = {LR_NAME: "#2a78d6", BOOST_NAME: "#eb6834"}
CLASS_COLORS = {"Phishing": "#6250d6", "Legitimate": "#1baf7a"}
SEQ_BLUE = ["#cde2fb", "#86b6ef", "#2a78d6", "#1c5cab", "#0d366b"]
DIVERGING = [[0, "#d03b3b"], [0.5, "#f0efec"], [1, "#2a78d6"]]
CLASS_LABELS = {1: "Phishing", 0: "Legitimate"}


def plot(fig, **layout):
    """Render a Plotly figure with shared layout defaults."""
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10), legend_title_text="", **layout)
    st.plotly_chart(fig, width="stretch")


def confusion_fig(cm, title):
    """Heatmap of a 2x2 confusion matrix with counts in each cell."""
    labels = ["Legitimate", "Phishing"]
    fig = px.imshow(cm, x=labels, y=labels, text_auto=True, color_continuous_scale=SEQ_BLUE,
                    labels=dict(x="Predicted", y="Actual", color="Sites"))
    fig.update_layout(title=title, coloraxis_showscale=False)
    return fig


def cm_caption(cm):
    """One-line description of false negatives (missed phishing) and false alarms."""
    tn, fp, fn, tp = cm.ravel()
    return f"Missed phishing (false negatives): **{fn}** · False alarms (false positives): **{fp}**"
