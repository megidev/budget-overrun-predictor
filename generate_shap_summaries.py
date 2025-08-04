import pandas as pd
import joblib
import shap
from preprocessing import preprocess_logistics_data  
from shap_summaries_utils import shap_summary_categorical, shap_summary_numeric
import os

# ----- Parameters -----
numerical_cols = [
    "route_distance_km", "shipment_weight_kg", "fuel_cost_per_litre",
    "estimated_duration_days", "driver_experience_years",
    "year", "month", "day_of_week", "is_weekend"
]
categorical_cols = ["vehicle_type", "weather_conditions"]

# ----- Load data, encoder, and model -----
df = pd.read_csv("dataset/sample_logistics_dataset.csv")
encoder = joblib.load("model/budget_encoder.pkl")
model = joblib.load("model/budget_model.pkl")

# ----- Preprocess features -----
X_final = preprocess_logistics_data(df, encoder, numerical_cols, categorical_cols)

# ----- (Optional) Match train/test split as before -----
# from sklearn.model_selection import train_test_split
# y = df["budget_overrun"]
# X_train, X_test, y_train, y_test = train_test_split(
#     X_final, y, test_size=0.2, stratify=y, random_state=42
# )
# For summaries, you can use X_final directly:

# ----- SHAP explanations -----
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_final)

import numpy as np

mean_shap = pd.Series(np.abs(shap_values).mean(axis=0), index=X_final.columns)

# ---- Summaries (assuming your summary functions are imported) ----
cat_summaries = shap_summary_categorical(mean_shap, 'vehicle_type_', 'vehicle type')
num_summaries = [
    shap_summary_numeric(mean_shap, 'route_distance_km', 'Route Distance (km)'),
    shap_summary_numeric(mean_shap, 'estimated_duration_days', 'Estimated Duration (days)')
]

# ---- Markdown formatting ----
markdown_block = "### SHAP Feature Impact Summaries\n\n"
for summary in cat_summaries + num_summaries:
    markdown_block += f"- {summary}\n"

os.makedirs("files", exist_ok=True)
with open("files/shap_summaries.md", "w") as f:
    f.write(markdown_block)

print("SHAP Markdown summary saved to model/shap_summaries.md")
