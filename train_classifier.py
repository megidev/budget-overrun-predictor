import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier
import joblib
import os


df = pd.read_csv("dataset/sample_logistics_dataset.csv")


df["timestamp"] = pd.to_datetime(df["timestamp"])
df["year"] = df["timestamp"].dt.year
df["month"] = df["timestamp"].dt.month
df["day_of_week"] = df["timestamp"].dt.dayofweek
df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)

# Define features 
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

# Upsampling after train/test split
from sklearn.utils import resample

# Combine X_train and y_train for resampling
train = pd.concat([X_train, y_train.reset_index(drop=True)], axis=1)

# Separate majority and minority classes
majority = train[train['budget_overrun'] == 1]
minority = train[train['budget_overrun'] == 0]

# Upsample minority class
minority_upsampled = resample(
    minority,
    replace=True,
    n_samples=len(majority),    # Match number of majority class
    random_state=42
)

# Combine and shuffle
train_upsampled = pd.concat([majority, minority_upsampled]).sample(frac=1, random_state=42)

# Split back to X and y
X_train_upsampled = train_upsampled.drop('budget_overrun', axis=1)
y_train_upsampled = train_upsampled['budget_overrun']

# ------------------------------------------

# Train model
#model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
#model.fit(X_train_upsampled, y_train_upsampled)

#start hyperparameter tuning
from sklearn.model_selection import GridSearchCV

param_grid = {
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.1, 0.2],
    'n_estimators': [100, 200, 300],
    'min_child_weight': [1, 3, 5],
    'subsample': [0.7, 0.8, 1],
    'colsample_bytree': [0.7, 0.8, 1]
}

xgb = XGBClassifier(eval_metric='logloss', random_state=42)

grid_search = GridSearchCV(
    estimator=xgb,
    param_grid=param_grid,
    scoring='f1',
    cv=3,
    verbose=2,
    n_jobs=-1
)

grid_search.fit(X_train_upsampled, y_train_upsampled)

print("Best parameters found:", grid_search.best_params_)
print("Best cross-validation F1:", grid_search.best_score_)

model = grid_search.best_estimator_
#end hyperparameter tuning 


output_path_model = os.path.join('model', 'budget_model.pkl')
output_path_encoder = os.path.join('model', 'budget_encoder.pkl')
joblib.dump(model, output_path_model)
joblib.dump(encoder, output_path_encoder)

print("Model training complete. Files saved: budget_model.pkl, budget_encoder.pkl")

#test model performance
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

# Predicting on test set
y_pred = model.predict(X_test)

# Metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
conf_matrix = confusion_matrix(y_test, y_pred)

print(f"Accuracy:  {accuracy:.3f}")
print(f"Precision: {precision:.3f}")
print(f"Recall:    {recall:.3f}")
print(f"F1-score:  {f1:.3f}")
print("Confusion Matrix:\n", conf_matrix)
print("\nDetailed classification report:")
print(classification_report(y_test, y_pred, digits=3))
