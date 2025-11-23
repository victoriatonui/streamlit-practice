import streamlit as st
import pandas as pd
import pickle
import numpy as np

# Page Config (Tab title and icon)
st.set_page_config(page_title="CA Housing Predictor", layout="centered")

# 1. Load the saved model (Cached to prevent reloading on every interaction)
@st.cache_resource
def load_model():
    with open('california_knn_pipeline.pkl', 'rb') as f:
        return pickle.load(f)

try:
    model = load_model()
except FileNotFoundError:
    st.error("Model file 'california_knn_pipeline.pkl' not found. Please ensure the file is in the same directory.")
    st.stop()

# Set the title of the app
st.title("California Housing Price Predictor")
st.markdown("Adjust the sliders below to estimate the median house value.")

st.divider()

st.subheader(" Location")

col1, col2 = st.columns(2)
with col1:
    latitude = st.number_input("Latitude", min_value=32.0, max_value=42.0, value=34.05, step=0.01)
with col2:
    longitude = st.number_input("Longitude", min_value=-125.0, max_value=-113.0, value=-118.24, step=0.01)

# Map Visualization
map_data = pd.DataFrame({'lat': [latitude], 'lon': [longitude]})
st.map(map_data, zoom=10)

st.divider()

st.subheader("Demographics & Income")

col3, col4, col5 = st.columns(3)
with col3:
    # Median Income is usually in tens of thousands (e.g., 3.0 = $30,000)
    med_inc = st.number_input("Median Income (in $10k)", min_value=0.0, max_value=15.0, value=3.0, step=0.1)
with col4:
    population = st.number_input("Population", min_value=0, max_value=100000, value=1000, step=50)
with col5:
    ave_occup = st.number_input("Avg Occupancy", min_value=1.0, value=3.0, step=0.1)

st.divider()

st.subheader(" Property Details")

col6, col7, col8 = st.columns(3)
with col6:
    house_age = st.number_input("House Age (Years)", min_value=0, max_value=100, value=25)
with col7:
    num_rooms = st.number_input("Total Rooms", min_value=1, max_value=10000, value=50)
with col8:
    num_bedrooms = st.number_input("Total Bedrooms", min_value=1, max_value=5000, value=10)

col9, col10 = st.columns(2)
with col9:
    ave_rooms = st.number_input("Avg Rooms per Household", min_value=1.0, value=5.0, step=0.1)
with col10:
    ave_bedrms = st.number_input("Avg Bedrooms per Household", min_value=1.0, value=1.0, step=0.1)

st.divider()

# Center the button
_, center_col, _ = st.columns([1, 2, 1])

with center_col:
    predict_btn = st.button("Predict Price", type="primary", use_container_width=True)

if predict_btn:
    # prepare input data
    input_data = pd.DataFrame(
        np.array([[med_inc, house_age, num_rooms, num_bedrooms, population, ave_rooms, ave_bedrms, longitude, latitude, ave_occup]]),
        columns=["MedInc", "HouseAge", "TotalRooms", "TotalBedrooms", "Population", "AveRooms", "AveBedrms", "Longitude", "Latitude", "AveOccup"],
    )

    try:
        prediction = model.predict(input_data)
        result = prediction[0]
        
        # Display result using a metric card
        st.success("Prediction Complete!")
        st.metric(label="Estimated House Price", value=f"${result:,.2f}")
        
    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")