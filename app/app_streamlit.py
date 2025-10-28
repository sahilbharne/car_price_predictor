import streamlit as st
import pandas as pd
import joblib
import numpy as np

# ✅ Load model
model = joblib.load("models/car_price_model.pkl")
st.set_page_config(page_title="Car Price Predictor", layout="centered")

st.title("🚗 Car Price Predictor")
st.write("Predict the selling price of your car using Machine Learning!")

# --- Load model features ---
feature_names = model.feature_names_in_

# --- Sidebar Inputs ---
st.sidebar.header("Enter Car Details")

# Numeric inputs
km_driven = st.sidebar.number_input("Kilometers Driven", min_value=0, max_value=300000, step=1000, value=30000)
car_age = st.sidebar.number_input("Car Age (in years)", min_value=0, max_value=50, step=1, value=5)

# Dropdowns
companies = ['Audi', 'Bmw', 'Chevrolet', 'Daewoo', 'Datsun', 'Fiat', 'Force', 'Ford', 'Honda', 'Hyundai',
             'Isuzu', 'Jaguar', 'Jeep', 'Kia', 'Land', 'Mahindra', 'Maruti', 'Mercedes-Benz', 'Mg',
             'Mitsubishi', 'Nissan', 'Opelcorsa', 'Renault', 'Skoda', 'Tata', 'Toyota', 'Volkswagen', 'Volvo']
fuels = ['Diesel', 'Electric', 'LPG', 'Petrol']
seller_types = ['Individual', 'Trustmark Dealer']
transmissions = ['Manual', 'Automatic']
owners = ['First Owner', 'Second Owner', 'Third Owner', 'Fourth & Above Owner', 'Test Drive Car']

company = st.sidebar.selectbox("Company", companies)
fuel = st.sidebar.selectbox("Fuel Type", fuels)
seller_type = st.sidebar.selectbox("Seller Type", seller_types)
transmission = st.sidebar.selectbox("Transmission Type", transmissions)
owner = st.sidebar.selectbox("Owner Type", owners)

# --- Create full input dict with all zeros ---
input_dict = {col: 0 for col in feature_names}

# --- Add numerical features ---
input_dict["km_driven"] = km_driven
input_dict["car_age"] = car_age

# --- Helper: match feature names dynamically (case-insensitive) ---
def activate_feature(prefix, value):
    target = f"{prefix}_{value}".lower()
    for col in input_dict.keys():
        if col.lower() == target:
            input_dict[col] = 1

# --- Activate one-hot features ---
activate_feature("fuel", fuel)
activate_feature("seller_type", seller_type)
activate_feature("transmission", transmission)
activate_feature("owner", owner)
activate_feature("company", company)

# --- Convert to DataFrame ---
input_df = pd.DataFrame([input_dict])

st.subheader("🔍 Input Summary")
st.write(input_df)

# --- Predict button ---
if st.button("💰 Predict Price"):
    predicted_price = model.predict(input_df)[0]
    st.success(f"### Estimated Selling Price: ₹{predicted_price:,.2f}")
