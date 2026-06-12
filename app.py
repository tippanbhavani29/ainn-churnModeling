import streamlit as st

# MUST BE FIRST STREAMLIT COMMAND
st.set_page_config(
    page_title="Employee Attrition Prediction",
    layout="wide"
)

import pandas as pd
import numpy as np
import joblib
from tensorflow.keras.models import load_model


# ===================================
# LOAD ASSETS
# ===================================

@st.cache_resource
def load_assets():

    model = load_model(
        "models/employee_attrition_ann.keras"
    )

    scaler = joblib.load(
        "models/scaler.pkl"
    )

    feature_columns = joblib.load(
        "models/feature_columns.pkl"
    )

    return model, scaler, feature_columns


model, scaler, feature_columns = load_assets()

# ===================================
# PAGE
# ===================================

st.title("Employee Attrition Prediction")

# ===================================
# INPUTS
# ===================================

col1, col2 = st.columns(2)

with col1:

    age = st.number_input("Age", 18, 70, 30)
    daily_rate = st.number_input("Daily Rate", 100, 2000, 800)
    distance_from_home = st.number_input("Distance From Home", 1, 50, 5)
    education = st.selectbox("Education", [1, 2, 3, 4, 5])
    environment_satisfaction = st.selectbox("Environment Satisfaction", [1, 2, 3, 4])
    hourly_rate = st.number_input("Hourly Rate", 10, 200, 80)
    job_involvement = st.selectbox("Job Involvement", [1, 2, 3, 4])
    job_level = st.selectbox("Job Level", [1, 2, 3, 4, 5])

with col2:

    job_satisfaction = st.selectbox("Job Satisfaction", [1, 2, 3, 4])
    monthly_income = st.number_input("Monthly Income", 1000, 50000, 5000)
    total_working_years = st.number_input("Total Working Years", 0, 40, 5)
    work_life_balance = st.selectbox("Work Life Balance", [1, 2, 3, 4])
    years_at_company = st.number_input("Years At Company", 0, 40, 5)

    business_travel = st.selectbox(
        "Business Travel",
        ["Non-Travel", "Travel_Rarely", "Travel_Frequently"]
    )

    marital_status = st.selectbox(
        "Marital Status",
        ["Divorced", "Married", "Single"]
    )

    overtime = st.selectbox(
        "OverTime",
        ["No", "Yes"]
    )

# ===================================
# PREDICTION
# ===================================

if st.button("Predict Attrition"):

    try:

        input_df = pd.DataFrame(
            0,
            index=[0],
            columns=feature_columns
        )

        # Numerical Features
        feature_map = {
            "Age": age,
            "DailyRate": daily_rate,
            "DistanceFromHome": distance_from_home,
            "Education": education,
            "EnvironmentSatisfaction": environment_satisfaction,
            "HourlyRate": hourly_rate,
            "JobInvolvement": job_involvement,
            "JobLevel": job_level,
            "JobSatisfaction": job_satisfaction,
            "MonthlyIncome": monthly_income,
            "TotalWorkingYears": total_working_years,
            "WorkLifeBalance": work_life_balance,
            "YearsAtCompany": years_at_company,
        }

        for col, value in feature_map.items():
            if col in input_df.columns:
                input_df[col] = value

        # One Hot Encoding

        bt_col = f"BusinessTravel_{business_travel}"
        if bt_col in input_df.columns:
            input_df[bt_col] = 1

        ms_col = f"MaritalStatus_{marital_status}"
        if ms_col in input_df.columns:
            input_df[ms_col] = 1

        if overtime == "Yes":
            if "OverTime_Yes" in input_df.columns:
                input_df["OverTime_Yes"] = 1

        # Scale
        input_scaled = scaler.transform(input_df)

        # Predict
        prediction = model.predict(
            input_scaled,
            verbose=0
        )

        probability = float(prediction[0][0])

        st.subheader("Prediction Result")

        st.metric(
            "Attrition Probability",
            f"{probability:.2%}"
        )

        if probability >= 0.7:
            st.error("🔴 High Attrition Risk")

        elif probability >= 0.4:
            st.warning("🟡 Medium Attrition Risk")

        else:
            st.success("🟢 Low Attrition Risk")

    except Exception as e:

        st.error(f"Error: {e}")

        st.write("Feature Count Expected:", len(feature_columns))
        st.write("Input Shape:", input_df.shape)

        with st.expander("Feature Columns"):
            st.write(feature_columns)