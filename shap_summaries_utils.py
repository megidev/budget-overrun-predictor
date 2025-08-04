import pandas as pd


def shap_summary_categorical(mean_shap_series, prefix, label):
    """
    Generate SHAP-backed textual summaries for one-hot encoded categorical features.

    Parameters:
    - mean_shap_series: pandas Series with mean SHAP values (indexed by feature name)
    - prefix: string prefix for one-hot encoded features (e.g., 'vehicle_type_')
    - label: human-readable label for the category (e.g., 'vehicle type')

    Returns:
    - List of summary strings
    """
    summaries = []
    
    cat_features = [col for col in mean_shap_series.index if col.startswith(prefix)]
    for cat_feat in cat_features:
        cat_value = cat_feat.replace(prefix, '')
        shap_val = mean_shap_series[cat_feat]
        direction = "increases" if shap_val > 0 else "decreases"
        # Ignoring features with very low importance
        if abs(shap_val) < 0.01 * mean_shap_series.abs().max():
            continue
        summary = (f"On average, having {label} '{cat_value}' {direction} "
                   f"the likelihood of a budget overrun by {abs(shap_val):.3f} (SHAP value).")
        summaries.append(summary)
    return summaries

def shap_summary_numeric(mean_shap_series, feature_name, label):
    """
    Generate SHAP-backed summary for a raw numeric feature.

    Parameters:
    - mean_shap_series: pandas Series with mean SHAP values (indexed by feature name)
    - feature_name: exact name of the feature in SHAP
    - label: human-readable name for the feature

    Returns:
    - Summary string
    """
    shap_val = mean_shap_series[feature_name]
    direction = "increases" if shap_val > 0 else "decreases"
    summary = (f"On average, higher values of '{label}' {direction} "
               f"the likelihood of a budget overrun by {abs(shap_val):.3f} (SHAP value).")
    return summary
