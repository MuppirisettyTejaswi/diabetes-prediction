
%%writefile /content/app.py

import streamlit as st
import pandas as pd
import joblib
import os

# Page configuration
st.set_page_config(
    page_title="Diabetes Prediction",
    page_icon="🩺",
    layout="centered"
)

# Load trained model
MODEL_PATH = os.path.join(os.path.dirname(__file__), "diabetes_logistic_model.pkl")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except Exception as e:
    st.error("Unable to load the trained model.")
    st.write("Error:", str(e))
    st.stop()

# Application title
st.title("🩺 Diabetes Prediction System")

st.write(
    "Enter the patient details below to predict "
    "the possibility of diabetes."
)

st.divider()

st.subheader("Patient Information")

Pregnancies = st.number_input("Number of Pregnancies", 0, 20, 1)
Glucose = st.number_input("Glucose Level", 0, 300, 120)
BloodPressure = st.number_input("Blood Pressure", 0, 200, 70)
SkinThickness = st.number_input("Skin Thickness", 0, 100, 20)
Insulin = st.number_input("Insulin Level", 0, 900, 80)
BMI = st.number_input("BMI", 0.0, 80.0, 25.0)
DiabetesPedigreeFunction = st.number_input(
    "Diabetes Pedigree Function", 0.0, 3.0, 0.5
)
Age = st.number_input("Age", 1, 120, 30)

st.divider()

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
        "Educational demonstration only. "
        "This is not a medical diagnosis."
    )

st.divider()

st.caption("Developed using Python, Streamlit and Logistic Regression")
