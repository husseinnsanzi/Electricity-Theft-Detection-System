"""
Electricity Theft Detection System - Streamlit dashboard
Loads a trained XGBoost model and flags suspicious electricity-consumption
patterns from smart-meter data.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

st.set_page_config(page_title="Electricity Theft Detection",
                   page_icon="⚡", layout="wide")


# ---------- load the trained model ----------
@st.cache_resource
def load_model():
    model = joblib.load("theft_model.pkl")
    feature_columns = joblib.load("feature_columns.pkl")
    return model, feature_columns


model, FEATURE_COLUMNS = load_model()


# ---------- feature engineering (must match the training notebook) ----------
def build_features(daily):
    # clean: estimate missing days from neighbours, then fill any leftover with 0
    daily = daily.interpolate(axis=1, limit_direction="both").fillna(0)
    n_days = daily.shape[1]

    f = pd.DataFrame(index=daily.index)
    f["mean_consumption"]   = daily.mean(axis=1)
    f["std_consumption"]    = daily.std(axis=1)
    f["min_consumption"]    = daily.min(axis=1)
    f["max_consumption"]    = daily.max(axis=1)
    f["median_consumption"] = daily.median(axis=1)
    f["total_consumption"]  = daily.sum(axis=1)

    f["zero_days"]      = (daily == 0).sum(axis=1)
    f["zero_day_ratio"] = f["zero_days"] / n_days
    f["cv"]             = f["std_consumption"] / (f["mean_consumption"] + 1e-6)

    f["q25"] = daily.quantile(0.25, axis=1)
    f["q75"] = daily.quantile(0.75, axis=1)
    f["iqr"] = f["q75"] - f["q25"]

    low_threshold = f["mean_consumption"] * 0.25
    f["low_usage_ratio"] = daily.lt(low_threshold, axis=0).sum(axis=1) / n_days
    f["max_daily_drop"] = (-daily.diff(axis=1)).max(axis=1)
    f["skew"] = daily.skew(axis=1)

    return f[FEATURE_COLUMNS]


def split_columns(data):
    """Separate customer IDs and labels (if present) from the daily readings."""
    ids, labels = None, None
    work = data.copy()
    if "CONS_NO" in work.columns:
        ids = work["CONS_NO"].astype(str).values
        work = work.drop(columns=["CONS_NO"])
    if "FLAG" in work.columns:
        labels = work["FLAG"].values
        work = work.drop(columns=["FLAG"])
    work = work.apply(pd.to_numeric, errors="coerce")  # daily readings -> numeric
    return work, ids, labels


# ---------- interface ----------
st.title("⚡ Electricity Theft Detection System")
st.markdown(
    "A machine-learning tool that flags suspicious electricity-consumption patterns "
    "to support **revenue protection and grid reliability** — built with Rwanda's "
    "power network in mind. Upload smart-meter data (one row per customer, columns of "
    "daily kWh readings) or try the built-in sample."
)

st.sidebar.header("Settings")
threshold = st.sidebar.slider(
    "Risk threshold (probability to flag as theft)",
    0.05, 0.95, 0.50, 0.05,
    help="Lower it to catch more thieves (more false alarms); "
         "raise it to flag only the most suspicious customers.",
)

if "use_sample" not in st.session_state:
    st.session_state.use_sample = False
if st.sidebar.button("Try the sample data"):
    st.session_state.use_sample = True

uploaded = st.file_uploader("Upload meter data (CSV)", type=["csv"])

data = None
if uploaded is not None:
    data = pd.read_csv(uploaded)
    st.session_state.use_sample = False
elif st.session_state.use_sample:
    data = pd.read_csv("sample_meters.csv")

if data is None:
    st.info("Click **Try the sample data** in the sidebar, or upload your own CSV to begin.")
    st.stop()

# ---------- run the model ----------
daily, ids, labels = split_columns(data)
feats = build_features(daily)
proba = model.predict_proba(feats)[:, 1]
flagged = proba >= threshold

results = pd.DataFrame({
    "Customer": ids if ids is not None else [f"Customer {i}" for i in range(len(proba))],
    "Theft probability": proba.round(3),
    "Status": np.where(flagged, "⚠️ Suspicious", "OK"),
}).sort_values("Theft probability", ascending=False).reset_index(drop=True)

# ---------- summary metrics ----------
c1, c2, c3 = st.columns(3)
c1.metric("Customers analysed", len(proba))
c2.metric("Flagged as suspicious", int(flagged.sum()))
c3.metric("Flag rate", f"{100 * flagged.mean():.1f}%")

if labels is not None:
    caught = int(((labels == 1) & flagged).sum())
    total_thieves = int((labels == 1).sum())
    st.success(
        f"In this data the true answers are known: **{caught} of {total_thieves}** "
        f"actual thieves were caught at the current threshold."
    )

# ---------- results table ----------
st.subheader("Customers ranked by theft risk")
st.dataframe(results, use_container_width=True, height=400)

# ---------- probability distribution ----------
st.subheader("Distribution of theft probabilities")
fig, ax = plt.subplots(figsize=(8, 3))
ax.hist(proba, bins=30, color="#d9534f", alpha=0.85)
ax.axvline(threshold, color="black", linestyle="--", label=f"threshold = {threshold}")
ax.set_xlabel("Theft probability")
ax.set_ylabel("Number of customers")
ax.legend()
st.pyplot(fig)

st.caption(
    "Model: XGBoost trained on the SGCC smart-meter dataset. Each probability reflects "
    "how strongly a customer's consumption pattern resembles known theft behaviour."
)
