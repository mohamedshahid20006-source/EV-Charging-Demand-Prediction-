import streamlit as st
import pandas as pd
import joblib

from pathlib import Path

# =====================================
# PROJECT PATHS
# =====================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "cleaned_ev_charging_data.csv"

REGRESSION_PATH = BASE_DIR / "models" / "ev_demand_model.pkl"

CLASSIFICATION_PATH = BASE_DIR / "models" / "ev_demand_classifier.pkl"

OUTPUT_DIR = BASE_DIR / "outputs"


# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="EV Charging Demand Prediction",
    page_icon="⚡",
    layout="wide"
)


# =====================================
# LOAD DATA AND MODELS
# =====================================

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_regression_model():
    return joblib.load(REGRESSION_PATH)


@st.cache_resource
def load_classification_model():
    return joblib.load(CLASSIFICATION_PATH)


try:
    df = load_data()
    regression_model = load_regression_model()
    classification_model = load_classification_model()

except Exception as e:
    st.error(f"Unable to load project files: {e}")
    st.stop()


# =====================================
# HEADER
# =====================================

st.title("⚡ EV Charging Demand Prediction")

st.subheader(
    "Smart Electric Vehicle Charging Demand Prediction System"
)

st.write(
    "Predict EV charging demand using Machine Learning "
    "and Explainable AI techniques."
)

st.divider()


# =====================================
# NAVIGATION TABS
# =====================================

tab1, tab2, tab3, tab4 = st.tabs([
    "Regression Prediction",
    "Classification Prediction",
    "SHAP Analysis",
    "LIME Analysis"
])


# =====================================
# INPUT FUNCTION
# =====================================

def get_input_data(form_key):

    with st.form(form_key):

        st.subheader("Enter Charging Details")

        col1, col2 = st.columns(2)

        with col1:

            company = st.selectbox(
                "Charger Company",
                sorted(df["ChargerCompany"].dropna().unique().tolist()),
                key=f"{form_key}_company"
            )

            location = st.selectbox(
                "Charging Location",
                sorted(df["Location"].dropna().unique().tolist()),
                key=f"{form_key}_location"
            )

            charger_type = st.selectbox(
                "Charger Type",
                sorted(df["ChargerType"].dropna().unique().tolist()),
                key=f"{form_key}_charger_type"
            )

            duration = st.number_input(
                "Duration (Minutes)",
                min_value=1,
                max_value=1000,
                value=60,
                key=f"{form_key}_duration"
            )

        with col2:

            hour = st.slider(
                "Charging Hour",
                0,
                23,
                18,
                key=f"{form_key}_hour"
            )

            day = st.selectbox(
                "Day of Week",
                [
                    "Monday", "Tuesday", "Wednesday",
                    "Thursday", "Friday", "Saturday", "Sunday"
                ],
                key=f"{form_key}_day"
            )

            month = st.selectbox(
                "Month",
                list(range(1, 13)),
                key=f"{form_key}_month"
            )

        submitted = st.form_submit_button(
            "⚡ Predict Demand"
        )

    if submitted:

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

        return input_data

    return None


# =====================================
# TAB 1 - REGRESSION
# =====================================

with tab1:

    st.header("EV Charging Demand Regression")

    st.write(
        "Predict the expected EV charging demand."
    )

    input_data = get_input_data("regression_form")

    if input_data is not None:

        try:

            prediction = regression_model.predict(
                input_data
            )[0]

            st.success("Prediction Completed Successfully!")

            st.metric(
                "Predicted Charging Demand",
                f"{prediction:.2f}"
            )

        except Exception as e:

            st.error(f"Regression Error: {e}")


# =====================================
# TAB 2 - CLASSIFICATION
# =====================================

with tab2:

    st.header("EV Charging Demand Classification")

    st.write(
        "Classify charging demand into Normal Demand or High Demand."
    )

    input_data = get_input_data("classification_form")

    if input_data is not None:

        try:

            prediction = classification_model.predict(
                input_data
            )[0]

            probabilities = classification_model.predict_proba(
                input_data
            )[0]

            classes = list(classification_model.classes_)

            predicted_index = classes.index(prediction)

            confidence = probabilities[predicted_index]

            if prediction == 1:

                st.success("High Demand Predicted!")

            else:

                st.info("Normal Demand Predicted!")

            st.metric(
                "Prediction Confidence",
                f"{confidence * 100:.2f}%"
            )

            st.caption(
                "High Demand: Demand greater than or equal "
                "to the training dataset median (14.1)."
            )

        except Exception as e:

            st.error(f"Classification Error: {e}")


# =====================================
# TAB 3 - SHAP ANALYSIS
# =====================================

with tab3:

    st.header("SHAP Explainability Analysis")

    st.write(
        "SHAP explains how different input features "
        "influence model predictions."
    )

    shap_files = [

        (
            "Regression SHAP Summary",
            "regression_shap_summary.png"
        ),

        (
            "Regression SHAP Feature Importance",
            "regression_shap_importance.png"
        ),

        (
            "Classification SHAP Summary",
            "classification_shap_summary.png"
        ),

        (
            "Classification SHAP Feature Importance",
            "classification_shap_importance.png"
        )

    ]

    for title, filename in shap_files:

        st.subheader(title)

        file_path = OUTPUT_DIR / filename

        if file_path.exists():

            st.image(
                str(file_path),
                use_container_width=True
            )

        else:

            st.warning(f"File not found: {filename}")


# =====================================
# TAB 4 - LIME ANALYSIS
# =====================================

with tab4:

    st.header("LIME Explainability Analysis")

    st.write(
        "LIME explains individual model predictions "
        "using local feature explanations."
    )

    lime_files = [

        (
            "Regression LIME Explanation",
            "regression_lime_explanation.png"
        ),

        (
            "Classification LIME Explanation",
            "classification_lime_explanation.png"
        )

    ]

    for title, filename in lime_files:

        st.subheader(title)

        file_path = OUTPUT_DIR / filename

        if file_path.exists():

            st.image(
                str(file_path),
                use_container_width=True
            )

        else:

            st.warning(f"File not found: {filename}")


# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    "EV Charging Demand Prediction | "
    "Machine Learning Mini Project"
)