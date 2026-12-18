import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="centered",
)


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) * 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) * 2
    return float(2 * r * np.arcsin(np.sqrt(a)))


st.title("💳 Credit Card Fraud Detection System (v2)")
st.caption("Random Forest with Feature Engineering (Time + Distance) & Threshold Tuning")


@st.cache_resource
def load_model_bundle(path: str = "model.joblib"):
    return joblib.load(path)


try:
    bundle = load_model_bundle("model.joblib")
    model = bundle["model"]
    features = bundle["features"]
    threshold = float(bundle.get("threshold", 0.50))
except FileNotFoundError:
    st.error("model.joblib nahi mili. Pehle python train.py run karein.")
    st.stop()

# Default session state for working preset buttons
defaults = {
    "amt": 45.00,
    "city_pop": 3495,
    "lat": 36.0788,
    "long": -81.1781,
    "merch_lat": 36.1200,
    "merch_long": -81.1500,
    "hour": 14,
    "day_name": "Wednesday",
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

st.markdown("*Quick Test Presets:*")
p1, p2 = st.columns(2)
with p1:
    if st.button("Load Typical Local Purchase"):
        st.session_state.update(
            {
                "amt": 22.50,
                "merch_lat": 36.0900,
                "merch_long": -81.1600,
                "hour": 13,
                "day_name": "Tuesday",
            }
        )
with p2:
    if st.button("Load Late-Night High-Risk Purchase"):
        st.session_state.update(
            {
                "amt": 1150.00,
                "merch_lat": 37.8000,
                "merch_long": -82.9000,
                "hour": 2,
                "day_name": "Saturday",
            }
        )

st.subheader("Enter Transaction Details")
col1, col2 = st.columns(2)

with col1:
    amt = st.number_input("Transaction Amount ($)", min_value=0.01, max_value=100000.0, step=5.0, key="amt")
    lat = st.number_input("Cardholder Latitude (lat)", min_value=-90.0, max_value=90.0, format="%.4f", key="lat")
    long = st.number_input("Cardholder Longitude (long)", min_value=-180.0, max_value=180.0, format="%.4f", key="long")
    hour = st.slider("Transaction Hour (0–23)", min_value=0, max_value=23, key="hour")

with col2:
    city_pop = st.number_input("City Population (city_pop)", min_value=1, max_value=10000000, step=100, key="city_pop")
    merch_lat = st.number_input("Merchant Latitude (merch_lat)", min_value=-90.0, max_value=90.0, format="%.4f", key="merch_lat")
    merch_long = st.number_input("Merchant Longitude (merch_long)", min_value=-180.0, max_value=180.0, format="%.4f", key="merch_long")
    day_name = st.selectbox("Day of Week", days, key="day_name")

day_of_week = days.index(day_name)
is_weekend = 1 if day_of_week >= 5 else 0
distance_km = haversine_km(lat, long, merch_lat, merch_long)

st.info(f"Calculated Distance between Cardholder & Merchant: *{distance_km:.2f} km*")

input_df = pd.DataFrame(
    [
        {
            "amt": amt,
            "lat": lat,
            "long": long,
            "city_pop": city_pop,
            "merch_lat": merch_lat,
            "merch_long": merch_long,
            "hour": hour,
            "day_of_week": day_of_week,
            "is_weekend": is_weekend,
            "distance_km": distance_km,
        }
    ]
)[features]

if st.button("Predict Fraud Risk", type="primary"):
    fraud_prob = float(model.predict_proba(input_df)[0][1])
    st.divider()

    m1, m2, m3 = st.columns(3)
    m1.metric("Fraud Probability", f"{fraud_prob * 100:.2f}%")
    m2.metric("Legitimate Probability", f"{(1 - fraud_prob) * 100:.2f}%")
    m3.metric("Alert Threshold", f"{threshold * 100:.0f}%")

    st.progress(min(max(fraud_prob, 0.0), 1.0))

    if fraud_prob >= threshold:
        st.error("🚨 High Fraud Risk: Transaction flagged for verification.")
    elif fraud_prob >= threshold * 0.5:
        st.warning("⚠️ Moderate Risk: Unusual pattern detected.")
    else:
        st.success("✅ Low Risk: Transaction appears normal.")