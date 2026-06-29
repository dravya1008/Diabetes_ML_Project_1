import streamlit as st
import pickle
import numpy as np

# Set page configuration
st.set_page_config(
    page_title="Diabetes Prediction App",
    page_icon="🏥",
    layout="centered"
)

# Title and description
st.title("🏥 Diabetes Prediction App")
st.markdown("---")
st.write("Enter your health metrics below to predict diabetes risk.")

# Load the model
try:
    diabetes_model = pickle.load(open('diabetes_model.sav', 'rb'))
except FileNotFoundError:
    st.error("Error: diabetes_model.sav not found. Please ensure the model file is in the same directory.")
    st.stop()

# Create input form
st.subheader("Health Information")

col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input(
        "Pregnancies",
        min_value=0,
        max_value=20,
        value=0,
        step=1,
        help="Number of times pregnant"
    )
    
    glucose = st.number_input(
        "Glucose Level",
        min_value=0,
        max_value=300,
        value=120,
        step=1,
        help="Plasma glucose concentration (mg/dL)"
    )
    
    blood_pressure = st.number_input(
        "Blood Pressure",
        min_value=0,
        max_value=200,
        value=70,
        step=1,
        help="Diastolic blood pressure (mmHg)"
    )
    
    skin_thickness = st.number_input(
        "Skin Thickness",
        min_value=0,
        max_value=100,
        value=20,
        step=1,
        help="Triceps skin fold thickness (mm)"
    )

with col2:
    insulin = st.number_input(
        "Insulin Level",
        min_value=0,
        max_value=900,
        value=79,
        step=1,
        help="2-Hour serum insulin (mu U/ml)"
    )
    
    bmi = st.number_input(
        "BMI",
        min_value=10.0,
        max_value=60.0,
        value=25.0,
        step=0.1,
        help="Body Mass Index"
    )
    
    dpf = st.number_input(
        "Diabetes Pedigree Function",
        min_value=0.0,
        max_value=2.5,
        value=0.5,
        step=0.01,
        help="Genetic predisposition to diabetes"
    )
    
    age = st.number_input(
        "Age",
        min_value=18,
        max_value=120,
        value=33,
        step=1,
        help="Age in years"
    )

st.markdown("---")

# Prediction button
if st.button("🔍 Predict Diabetes Risk", use_container_width=True):
    # Prepare input data
    input_data = np.array([[
        pregnancies,
        glucose,
        blood_pressure,
        skin_thickness,
        insulin,
        bmi,
        dpf,
        age
    ]])
    
    # Make prediction
    prediction = diabetes_model.predict(input_data)
    
    # Display result
    st.markdown("---")
    if prediction[0] == 0:
        st.success("✅ **Result: Not Diabetic**")
        st.info("Based on the provided health metrics, the person is predicted to NOT have diabetes.")
    else:
        st.warning("⚠️ **Result: Diabetic**")
        st.error("Based on the provided health metrics, the person is predicted to HAVE diabetes. Please consult a healthcare professional.")

# Footer
st.markdown("---")
st.caption("Disclaimer: This prediction model is for educational purposes only. Always consult with a healthcare professional for medical advice.")
