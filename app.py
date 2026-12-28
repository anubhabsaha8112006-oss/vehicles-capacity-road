import numpy as np
import joblib
import streamlit as st
model = joblib.load("model.pkl")
st.title("Road capacity_vehicles_per_hour Predictor")
st.write("Input The Neccessary Features.")
Road_type = st.selectbox("Road Type : ",["Toll Road", "Residential Road", "collector road", "Local Road", "Arterial Road"])
lanes = st.number_input("Lanes : ", max_value=8 , min_value=1)
speed_limit_kmh = st.number_input("speed_limit_kmh : ")
Has_bus_lane = st.selectbox("Has Their Any Bus Lane : ", ["Yes", "No"])
toll_rate_rp = st.number_input("Toll Rate : ")
avg_daily_traffic = st.number_input("avg_daily_traffic")

if Road_type == "Toll Road":
    road_type = 0
elif Road_type == "Residential Road":
    road_type = 1
elif Road_type == "collector road":
    road_type = 2
elif Road_type == "Local Road":
    road_type = 3
else:
    4


if Has_bus_lane == "Yes":
    has_bus_lane = 1
else:
    has_bus_lane = 0

if st.button("Predict"):
    inputs = np.array([[
        road_type, lanes, speed_limit_kmh, has_bus_lane, toll_rate_rp, avg_daily_traffic
    ]])
    prediction = model.predict(inputs)
    st.success(f"The capacity vehicles per hour : {prediction[0]}")