import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="EV Charging Demand Prediction",
    page_icon="⚡",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "ev_demand_model.pkl"


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )
    return joblib.load(MODEL_PATH)


st.title("⚡ EV Charging Demand Prediction")
st.subheader("Electric Vehicle Charging Demand Prediction System")

st.write("Predict EV charging demand using Machine Learning.")

st.divider()
st.header("Enter Charging Details")

col1, col2 = st.columns(2)

with col1:
    company = st.selectbox("Charger Company", [0, 1])

    location = st.selectbox(
        "Charging Location",
        [
            "hotel", "company", "apartment", "resort",
            "public area", "public institution",
            "restaurant", "accommodation", "golf",
            "sightseeing", "market", "camping",
            "public parking lot", "bus garage"
        ]
    )

    charger_type = st.selectbox("Charger Type", [0, 1])

    duration = st.number_input(
        "Duration (Minutes)", min_value=1, value=60
    )

with col2:
    hour = st.slider("Charging Hour", 0, 23, 18)

    day = st.selectbox(
        "Day",
        [
            "Monday", "Tuesday", "Wednesday",
            "Thursday", "Friday", "Saturday", "Sunday"
        ]
    )

    month = st.selectbox("Month", list(range(1, 13)))

if st.button("Predict Charging Demand"):
    try:
        model = load_model()

        days = [
            "Monday", "Tuesday", "Wednesday",
            "Thursday", "Friday", "Saturday", "Sunday"
        ]

        input_data = pd.DataFrame([{
            "ChargerCompany": company,
            "Location": location,
            "ChargerType": charger_type,
            "Duration": duration,
            "Hour": hour,
            "DayOfWeek": days.index(day),
            "Month": month
        }])

        prediction = model.predict(input_data)[0]

        st.success("Prediction Completed!")
        st.metric("Predicted Demand", f"{prediction:.2f}")

    except Exception as e:
        st.error(f"Prediction Error: {e}")
