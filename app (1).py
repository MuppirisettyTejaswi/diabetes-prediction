
import streamlit as st
import pandas as pd
import joblib

# Load trained Logistic Regression pipeline
model = joblib.load("diabetes_logistic_model.pkl")

# Page configuration
st.set_page_config(
    page_title="Diabetes Prediction",
    page_icon="🩺",
    layout="centered"
)

# Application title
st.title("🩺 Diabetes Prediction System")

st.write(
    "Enter the patient details below to predict "
    "the possibility of diabetes."
)

st.divider()

# User inputs
st.subheader("Patient Information")

Pregnancies = st.number_input(
    "Number of Pregnancies",
    min_value=0,
    max_value=20,
    value=1
)

Glucose = st.number_input(
    "Glucose Level",
    min_value=0,
    max_value=300,
    value=120
)

BloodPressure = st.number_input(
    "Blood Pressure",
    min_value=0,
    max_value=200,
    value=70
)

SkinThickness = st.number_input(
    "Skin Thickness",
    min_value=0,
    max_value=100,
    value=20
)

Insulin = st.number_input(
    "Insulin Level",
    min_value=0,
    max_value=900,
    value=80
)

BMI = st.number_input(
    "BMI",
    min_value=0.0,
    max_value=80.0,
    value=25.0
)

DiabetesPedigreeFunction = st.number_input(
    "Diabetes Pedigree Function",
    min_value=0.0,
    max_value=3.0,
    value=0.5
)

Age = st.number_input(
    "Age",
    min_value=1,
    max_value=120,
    value=30
)

st.divider()

# Prediction
if st.button("Predict Diabetes", use_container_width=True):

    input_data = pd.DataFrame([{
        'Pregnancies': Pregnancies,
        'Glucose': Glucose,
        'BloodPressure': BloodPressure,
        'SkinThickness': SkinThickness,
        'Insulin': Insulin,
        'BMI': BMI,
        'DiabetesPedigreeFunction': DiabetesPedigreeFunction,
        'Age': Age
    }])

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(input_data)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("Prediction: Diabetes")
    else:
        st.success("Prediction: No Diabetes")

    st.write(
        "Estimated probability of diabetes:",
        f"{probability * 100:.2f}%"
    )

    st.progress(float(probability))

    st.info(
        "This application is for educational purposes only. "
        "It is not a medical diagnosis."
    )

st.divider()

st.caption("Developed using Python, Streamlit and Logistic Regression")
