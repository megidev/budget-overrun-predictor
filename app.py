
import streamlit as st
import pandas as pd
import joblib
from datetime import datetime

# Load model and encoder
model = joblib.load("model/budget_model.pkl")
encoder = joblib.load("model/budget_encoder.pkl")

st.title("🚚 Budget Overrun Predictor for Logistics Shipments")

st.markdown("Enter shipment details below to predict whether it will go **over budget**.")

with st.form("prediction_form"):
    route_distance_km = st.number_input("Route Distance (km)", min_value=10, max_value=2000, value=300)
    shipment_weight_kg = st.number_input("Shipment Weight (kg)", min_value=50, max_value=10000, value=1500)
    fuel_cost_per_litre = st.number_input("Fuel Cost per Litre", min_value=0.5, max_value=5.0, value=1.5, step=0.01)
    estimated_duration_days = st.number_input("Estimated Duration (days)", min_value=1, max_value=30, value=5)
    driver_experience_years = st.slider("Driver Experience (years)", min_value=0, max_value=40, value=10)
    vehicle_type = st.selectbox("Vehicle Type", ["Truck", "Van", "Motorbike"])
    weather_conditions = st.selectbox("Weather Conditions", ["Clear", "Rain", "Storm", "Fog"])
    timestamp = st.date_input("Shipment Date", value=datetime.today())

    submitted = st.form_submit_button("Predict")

    if submitted:
        # Convert timestamp to time features
        date = pd.to_datetime(timestamp)
        year = date.year
        month = date.month
        day_of_week = date.dayofweek
        is_weekend = int(day_of_week in [5, 6])

        # Create input DataFrame
        sample = pd.DataFrame([{
            "route_distance_km": route_distance_km,
            "shipment_weight_kg": shipment_weight_kg,
            "fuel_cost_per_litre": fuel_cost_per_litre,
            "estimated_duration_days": estimated_duration_days,
            "driver_experience_years": driver_experience_years,
            "vehicle_type": vehicle_type,
            "weather_conditions": weather_conditions,
            "year": year,
            "month": month,
            "day_of_week": day_of_week,
            "is_weekend": is_weekend
        }])

        # Encode categorical features
        categorical_cols = ["vehicle_type", "weather_conditions"]
        numerical_cols = [col for col in sample.columns if col not in categorical_cols]

        X_cat = encoder.transform(sample[categorical_cols])
        X_cat_df = pd.DataFrame(X_cat.toarray(), columns=encoder.get_feature_names_out())

        # Combine features
        X_final = pd.concat([sample[numerical_cols].reset_index(drop=True), X_cat_df.reset_index(drop=True)], axis=1)

        # Predict
        prediction = model.predict(X_final)[0]
        confidence = model.predict_proba(X_final)[0][1] if prediction == 1 else model.predict_proba(X_final)[0]()

        result = "🚨 Over Budget" if prediction == 1 else "✅ Within Budget"
        st.subheader("Prediction:")
        st.success(result)
        st.write(f"**Confidence:** {confidence:.2%}")
