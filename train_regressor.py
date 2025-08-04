import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor
import joblib
import os

# Load the dataset
df = pd.read_csv("dataset/sample_logistics_dataset.csv")

# Convert timestamp to datetime and extract date-related features
df["timestamp"] = pd.to_datetime(df["timestamp"])
df["year"] = df["timestamp"].dt.year
df["month"] = df["timestamp"].dt.month
df["day_of_week"] = df["timestamp"].dt.dayofweek
df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)

# Drop irrelevant or leaky fields
drop_cols = ["shipment_id", "budget_overrun", "budget_allocated"]
df = df.drop(columns=drop_cols)

# Define features and target
categorical_cols = ["vehicle_type", "weather_conditions"]
numerical_cols = [
    "route_distance_km", "shipment_weight_kg", "fuel_cost_per_litre",
    "estimated_duration_days", "driver_experience_years",
    "year", "month", "day_of_week", "is_weekend"
]
target_col = "actual_cost"

# One-hot encode categorical variables
encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
X_cat = encoder.fit_transform(df[categorical_cols])
X_cat_df = pd.DataFrame(X_cat, columns=encoder.get_feature_names_out(categorical_cols))

# Combine numerical and encoded categorical features
X_num = df[numerical_cols].reset_index(drop=True)
X = pd.concat([X_num, X_cat_df.reset_index(drop=True)], axis=1)
y = df[target_col]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train XGBoost regressor
model = XGBRegressor(
    objective='reg:squarederror',
    n_estimators=100,
    learning_rate=0.1,
    max_depth=6,
    random_state=42
)
model.fit(X_train, y_train)

# Predict on test set
y_pred = model.predict(X_test)

# Apply buffer policy to generate recommended budget
BUFFER_FACTOR = 1.2  # e.g., 20% buffer
recommended_budget = y_pred * BUFFER_FACTOR

# Create a combined dataframe for analysis
results_df = pd.DataFrame({
    "predicted_cost": y_pred,
    "recommended_budget": recommended_budget,
    "actual_cost": y_test.values
})
results_df["overrun_if_budget_used"] = (results_df["actual_cost"] > results_df["recommended_budget"]).astype(int)

# Save model and encoder
os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/predicted_cost_model.pkl")
joblib.dump(encoder, "model/categorical_encoder.pkl")

print("Model training complete.")
print("Saved model and encoder to `model/` directory.")
print("Sample predictions:\n")
print(results_df.head())



from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

mae = mean_absolute_error(results_df["actual_cost"], results_df["predicted_cost"])
mse = mean_squared_error(results_df["actual_cost"], results_df["predicted_cost"])
rmse = np.sqrt(mse)
r2 = r2_score(results_df["actual_cost"], results_df["predicted_cost"])

print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R²: {r2:.3f}")
