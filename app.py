import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

# ----------------------------
# Load Dataset
# ----------------------------
df = pd.read_csv("car_prediction_data.csv")

# ----------------------------
# Data Cleaning
# ----------------------------
df["Car_Age"] = 2025 - df["Year"]

df.drop(["Car_Name", "Year"], axis=1, inplace=True)

# Convert categorical columns
df = pd.get_dummies(
    df,
    columns=["Fuel_Type", "Seller_Type", "Transmission"],
    drop_first=True
)

# ----------------------------
# Features and Target
# ----------------------------
X = df.drop("Selling_Price", axis=1)
y = df["Selling_Price"]

# ----------------------------
# Train Model
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# ----------------------------
# Streamlit UI
# ----------------------------
st.title("🚗 Car Price Prediction Dashboard")

st.sidebar.header("Enter Car Details")

present_price = st.sidebar.number_input(
    "Present Price (Lakhs)",
    min_value=0.0,
    value=5.0
)

kms_driven = st.sidebar.number_input(
    "KMs Driven",
    min_value=0,
    value=20000
)

owner = st.sidebar.selectbox(
    "Owner",
    [0,1,2,3]
)

car_age = st.sidebar.slider(
    "Car Age",
    0,
    20,
    5
)

fuel = st.sidebar.selectbox(
    "Fuel Type",
    ["Petrol","Diesel"]
)

seller = st.sidebar.selectbox(
    "Seller Type",
    ["Dealer","Individual"]
)

transmission = st.sidebar.selectbox(
    "Transmission",
    ["Manual","Automatic"]
)

# ----------------------------
# Input Data
# ----------------------------
input_data = pd.DataFrame({
    "Present_Price":[present_price],
    "Kms_Driven":[kms_driven],
    "Owner":[owner],
    "Car_Age":[car_age],
    "Fuel_Type_Diesel":[1 if fuel=="Diesel" else 0],
    "Fuel_Type_Petrol":[1 if fuel=="Petrol" else 0],
    "Seller_Type_Individual":[1 if seller=="Individual" else 0],
    "Transmission_Manual":[1 if transmission=="Manual" else 0]
})

# Match training columns
for col in X.columns:
    if col not in input_data.columns:
        input_data[col] = 0

input_data = input_data[X.columns]

# ----------------------------
# Prediction
# ----------------------------
prediction = model.predict(input_data)

st.subheader("Predicted Car Price")

st.success(f"₹ {prediction[0]:.2f} Lakhs")

# ----------------------------
# Feature Importance
# ----------------------------
st.subheader("Feature Importance")

importance = model.feature_importances_

feature_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance
})

feature_df = feature_df.sort_values(
    by="Importance",
    ascending=False
)

fig, ax = plt.subplots(figsize=(8,5))
ax.barh(
    feature_df["Feature"],
    feature_df["Importance"]
)

plt.xlabel("Importance")
plt.ylabel("Features")
plt.title("Feature Importance")

st.pyplot(fig)

# ----------------------------
# Dataset Preview
# ----------------------------
st.subheader("Dataset Preview")
st.dataframe(df.head())