from shap_summary_utils import (
    generate_shap_summaries_by_category,
    generate_shap_summary_for_numeric_feature,
)

# Assume `mean_shap` is already defined from SHAP analysis

# Categorical summaries
vehicle_summaries = generate_shap_summaries_by_category(mean_shap, prefix="vehicle_type_", label="vehicle type")
weather_summaries = generate_shap_summaries_by_category(mean_shap, prefix="weather_conditions_", label="weather conditions")

# Numeric feature summary
driver_experience_summary = generate_shap_summary_for_numeric_feature(
    mean_shap, feature_name="driver_experience_years", label="driver experience (years)"
)

# Combine and use
all_summaries = [driver_experience_summary] + vehicle_summaries + weather_summaries

for line in all_summaries:
    print(line)

#optional for LLM grounding
with open("model/shap_llm_summaries.txt", "w") as f:
    f.write("\n".join(all_summaries))
