
import streamlit as st
import pandas as pd
import numpy as np
import joblib

from brain import brain_tab
from assistant import assistant_tab

# --------------------------------------------------
# PAGE SETUP
# --------------------------------------------------
st.set_page_config(
    page_title="HealthHub",
    page_icon="🩺",
    layout="wide"
)

# --------------------------------------------------
# SIMPLE CUSTOM STYLING
# --------------------------------------------------
st.markdown("""
<style>
    .block-container {
        max-width: 1150px;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    h1 {
        color: #203B53;
        font-weight: 650;
        letter-spacing: -1px;
    }

    h2, h3 {
        color: #294C63;
        font-weight: 600;
    }

    [data-testid="stTabs"] button {
        font-weight: 500;
    }

    [data-testid="stTabs"] button[aria-selected="true"] {
        color: #167C80;
    }

    div.stButton > button,
    div.stFormSubmitButton > button {
        border-radius: 7px;
        font-weight: 600;
        min-height: 2.6rem;
    }

    div[data-testid="stAlert"] {
        border-radius: 8px;
    }

    div[data-testid="stNumberInput"] input {
        border-radius: 6px;
    }

    hr {
        margin-top: 1rem;
        margin-bottom: 1.3rem;
    }
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# HEADER
# --------------------------------------------------
st.title("HealthHub")
st.caption("Health Screening System")
st.divider()

# --------------------------------------------------
# INPUT HELP
# --------------------------------------------------
HELP = {
    "sex": "0 = female, 1 = male",
    "chest": "Chest pain: 1 typical angina, 2 atypical, 3 non-anginal, 4 none",
    "fasting_blood_sugar": "1 if above 120 mg/dl, else 0",
    "resting_electrocardiographic_results": "ECG result: 0, 1 or 2",
    "exercise_induced_angina": "0 = no, 1 = yes",
    "slope": "ST segment slope: 1 up, 2 flat, 3 down",
    "number_of_major_vessels": "0 to 3",
    "thal": "3 normal, 6 fixed defect, 7 reversible defect",
}

# --------------------------------------------------
# SCREENING FUNCTION
# --------------------------------------------------
def screen(csv, target, model_file, zero_missing=(), fmt="%.2f"):
    data = pd.read_csv(csv).drop(columns=target)

    st.subheader("Enter details")
    st.caption("Fill in the measurements below.")

    row = {}
    columns = st.columns(2)

    for i, c in enumerate(data.columns):
        with columns[i % 2]:
            label = c.replace("_", " ").strip().title()

            row[c] = st.number_input(
                label,
                min_value=0.0,
                value=float(data[c].median()),
                format=fmt,
                help=HELP.get(c),
                key=model_file + c
            )

    if st.button("Check Result", key=model_file, type="primary"):
        X = pd.DataFrame([row])

        for c in zero_missing:
            X[c] = X[c].replace(0, np.nan)

        high = joblib.load(model_file).predict(X)[0] == 1

        st.session_state.setdefault("results", {})[model_file] = (
            "higher risk" if high else "lower risk"
        )

        st.divider()
        st.subheader("Result")

        if high:
            st.error("Higher risk indicated. Please consult a doctor.")
        else:
            st.success("Lower risk indicated. This does not rule out disease.")

        st.caption(
            "This result is based on a machine-learning model "
            "and is not a medical diagnosis."
        )

# --------------------------------------------------
# MAIN TABS
# --------------------------------------------------
diabetes, heart, brain, cancer, helper = st.tabs([
    "Diabetes",
    "Heart Disease",
    "Brain MRI",
    "Breast Cancer",
    "Assistant"
])

with diabetes:
    st.subheader("Diabetes Screening")
    st.info(
        "This model was trained on data from Pima Indian women aged 21+. "
        "Enter 0 for unknown skin thickness or insulin."
    )

    screen(
        "diabetes.csv",
        "Outcome",
        "diabetes_model.pkl",
        ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    )

with heart:
    st.subheader("Heart Disease Screening")
    screen("heart.csv", "class", "heart_model.pkl")

with brain:
    st.subheader("Brain MRI")
    brain_tab()

with cancer:
    st.subheader("Breast Cancer Screening")
    st.info("Enter measurements from a breast biopsy (FNA) report.")

    screen(
        "cancer.csv",
        "cancer",
        "cancer_model.pkl",
        fmt="%.4f"
    )

with helper:
    st.subheader("Assistant")
    assistant_tab()

# --------------------------------------------------
# FOOTER
# --------------------------------------------------
st.divider()
st.caption("HealthHub")
