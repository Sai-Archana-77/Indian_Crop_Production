
import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(
    page_title="Indian Crop Production Estimator",
    layout="wide"
)

# Load trained model
@st.cache_resource
def load_models():
    model = joblib.load('crop_production_model.pkl')
    encoders = joblib.load('crop_encoders.pkl')
    return model, encoders

model, encoders = load_models()

st.title("🌾 Indian Crop Production Estimator")

st.write(
    "Predict crop production using agricultural details."
)

st.subheader("Enter Agricultural Details")

state = st.selectbox(
    "State Name",
    encoders['State_Name'].classes_
)

district = st.selectbox(
    "District Name",
    encoders['District_Name'].classes_
)

crop_year = st.number_input(
    "Crop Year",
    min_value=1997,
    max_value=2030,
    value=2020
)

season = st.selectbox(
    "Season",
    encoders['Season'].classes_
)

crop = st.selectbox(
    "Crop Name",
    encoders['Crop'].classes_
)

area = st.number_input(
    "Cultivated Area",
    min_value=0.0,
    value=100.0
)

if st.button("Predict Production"):
    try:
        input_data = pd.DataFrame([{
            'State_Name': encoders['State_Name'].transform([state])[0],
            'District_Name': encoders['District_Name'].transform([district])[0],
            'Crop_Year': crop_year,
            'Season': encoders['Season'].transform([season])[0],
            'Crop': encoders['Crop'].transform([crop])[0],
            'Area': area
        }])

        log_prediction = model.predict(input_data)

        prediction = np.expm1(log_prediction[0])

        st.success(
            f"Predicted Production: {prediction:,.2f}"
        )

    except ValueError:
        st.error("Please select valid agricultural details.")
