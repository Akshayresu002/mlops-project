import streamlit as st
import joblib
import numpy as np

st.title("🏠 House Price Predictor")

area = st.number_input("Area (sq ft)", min_value=500)
bedrooms = st.number_input("Number of Bedrooms", min_value=1)
age = st.number_input("Age of House (years)", min_value=0)

if st.button("Predict Price"):
    model = joblib.load('model.joblib')
    prediction = model.predict([[area, bedrooms, age]])
    st.success(f"💰 Estimated Price: ${int(prediction[0])}")
