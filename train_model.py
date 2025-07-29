
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier
import joblib
import os

# Load dataset with raw timestamp
df = pd.read_csv("dataset/sample_logistics_dataset.csv")

# Convert timestamp and extract features
df["timestamp"] = pd.to_datetime(df["timestamp"])
df["year"] = df["timestamp"].dt.year
df["month"] = df["timestamp"].dt.month
df["day_of_week"] = df["timestamp"].dt.dayofweek
df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)

# Define features (include timestamp-derived)
categorical_cols = ["vehicle_type", "weather_conditions"]
numerical_cols = [
    "route_distance_km", "shipment_weight_kg", "fuel_cost_per_litre",
    "estimated_duration_days", "driver_experience_years",
    "year", "month", "day_of_week", "is_weekend"
]

X = df[numerical_cols + categorical_cols]
y = df["budget_overrun"]

# One-hot encode categorical columns
encoder = OneHotEncoder(handle_unknown='ignore')
X_cat = encoder.fit_transform(X[categorical_cols])
X_cat_df = pd.DataFrame(X_cat.toarray(), columns=encoder.get_feature_names_out())

# Combine numerical + encoded categorical
X_final = pd.concat([X[numerical_cols].reset_index(drop=True), X_cat_df.reset_index(drop=True)], axis=1)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X_final, y, test_size=0.2, stratify=y, random_state=42)

# Train model
model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
model.fit(X_train, y_train)

# Save model and encoder
output_path_model = os.path.join('model', 'budget_model.pkl')
output_path_encoder = os.path.join('model', 'budget_encoder.pkl')
joblib.dump(model, output_path_model)
joblib.dump(encoder, output_path_encoder)

print("Model training complete. Files saved: budget_model.pkl, budget_encoder.pkl")
