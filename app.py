import streamlit as st
import pickle
import numpy as np
import pandas as pd

# 1. Load the best-performing model (saved from your notebook)
try:
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
except FileNotFoundError:
    st.error("Error: 'model.pkl' not found. Please run your Jupyter Notebook first to save the model.")

# 2. App User Interface (UI)
st.set_page_config(page_title="Teacher Absenteeism AI", page_icon="🇹🇿")
st.title("🇹🇿 Teacher Absenteeism Predictor")
st.markdown("### Predicting Monthly Absentee Days for Government Primary Schools")

# 3. Create Input Form
with st.form("input_form"):
    st.info("Enter the teacher's details below to generate a prediction.")
    
    col1, col2 = st.columns(2)
    
    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        age = st.number_input("Age (Years)", 22, 60, 35)
        dist = st.slider("Distance to School (km)", 0.0, 5.0, 1.0)
        salary = st.number_input("Salary (TZS)", 500000, 1500000, 800000)
        
    with col2:
        loc = st.selectbox("School Location", ["Urban", "Sub-Urban", "Rural"])
        housing = st.selectbox("Government Housing Provided?", ["No", "Yes"])
        exp = st.number_input("Total Experience (Years)", 1, 35, 10)
        health = st.selectbox("Current Health Status", ["Healthy", "Unhealthy"])

    submit = st.form_submit_button("Generate Prediction")

# 4. Prediction Logic
if submit:
    # Mapping inputs to numerical values used during training
    gender_val = 1 if gender == "Female" else 0
    loc_val = {"Urban": 0, "Sub-Urban": 1, "Rural": 2}[loc]
    housing_val = 1 if housing == "Yes" else 0
    health_val = 1 if health == "Healthy" else 0
    
    # Create the feature array (Order must match your X_train columns exactly)
    # [Gender, Age, Distance_km, Salary_TZS, Location, Housing_Provided, Experience_Yrs, Health_Status]
    features = np.array([[gender_val, age, dist, salary, loc_val, housing_val, exp, health_val]])
    
    # Make Prediction
    prediction = model.predict(features)
    final_result = max(0, min(20, round(prediction[0], 1))) # Constraint: 0-20 days
    
    # Display Result
    st.success(f"### Predicted Absenteeism: {final_result} Days")
    st.write(f"The model estimates this teacher may be absent for approximately **{final_result} days** this month based on the provided factors.")
