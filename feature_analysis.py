import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
import os
import shap_summaries_utils
import numpy as np
def feature_analysis(): 
    # ----- Load model and encoder -----
    model = joblib.load('model/budget_model.pkl')
    encoder = joblib.load('model/budget_encoder.pkl')

    # ----- Load and preprocess data -----
    df = pd.read_csv("dataset/sample_logistics_dataset.csv")

    # Recreate timestamp-derived features (keep this in sync with your training script!)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["year"] = df["timestamp"].dt.year
    df["month"] = df["timestamp"].dt.month
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)

    categorical_cols = ["vehicle_type", "weather_conditions"]
    numerical_cols = [
        "route_distance_km", "shipment_weight_kg", "fuel_cost_per_litre",
        "estimated_duration_days", "driver_experience_years",
        "year", "month", "day_of_week", "is_weekend"
    ]

    # Optional: import from your utilities if you factor it out
    # from preprocessing import prepare_features
    def prepare_features(df, encoder, numerical_cols, categorical_cols):
        X = df[numerical_cols + categorical_cols]
        X_cat = encoder.transform(X[categorical_cols])
        X_cat_df = pd.DataFrame(X_cat.toarray(), columns=encoder.get_feature_names_out())
        X_final = pd.concat([X[numerical_cols].reset_index(drop=True), X_cat_df.reset_index(drop=True)], axis=1)
        return X_final

    X = prepare_features(df, encoder, numerical_cols, categorical_cols)

    # You can filter rows as needed, or use X directly

    # ----- SHAP analysis -----
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    # Global feature importance bar plot

    shap.summary_plot(shap_values, X, plot_type="bar", show=False)
    plt.tight_layout()
    os.makedirs("plots", exist_ok=True)
    plt.savefig("plots/shap_summary_bar.png", dpi=200)
    plt.close()

    # Violin plot for SHAP value distribution
    shap.summary_plot(shap_values, X, show=False)
    plt.tight_layout()
    plt.savefig("plots/shap_summary_violin.png", dpi=200)
    plt.close()

    print("SHAP plots saved.")

    return shap_values

shap_values = feature_analysis()


