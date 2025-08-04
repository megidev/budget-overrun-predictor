import pandas as pd

def preprocess_logistics_data(
    df: pd.DataFrame, 
    encoder, 
    numerical_cols: list, 
    categorical_cols: list
) -> pd.DataFrame:
    """
    Preprocesses logistics data for model input.

    Args:
        df: Raw dataframe.
        encoder: Fitted OneHotEncoder (use encoder.transform).
        numerical_cols: List of numeric feature column names.
        categorical_cols: List of categorical feature column names.

    Returns:
        X_final: DataFrame with all features (numerical + one-hot categorical).
    """
    # Derive features from timestamp if needed
    if 'timestamp' in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["year"] = df["timestamp"].dt.year
        df["month"] = df["timestamp"].dt.month
        df["day_of_week"] = df["timestamp"].dt.dayofweek
        df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    
    # Select and encode
    X = df[numerical_cols + categorical_cols]
    X_cat = encoder.transform(X[categorical_cols])
    X_cat_df = pd.DataFrame(X_cat.toarray(), columns=encoder.get_feature_names_out())
    X_final = pd.concat(
        [X[numerical_cols].reset_index(drop=True), X_cat_df.reset_index(drop=True)], axis=1
    )
    return X_final
