from flask import Flask, request, render_template, jsonify, session, redirect, url_for
import pandas as pd
import joblib
from datetime import datetime
from llm_utils import get_azure_openai_response
import os

from flask_session import Session  # pip install flask-session

# Flask setup
app = Flask(__name__)
app.secret_key = "your-secret-key"  # Set securely in production!
app.config['SESSION_TYPE'] = 'filesystem'
Session(app)

# Load models and encoders (on startup)
classifier_model = joblib.load("model/budget_model.pkl")
classifier_encoder = joblib.load("model/budget_encoder.pkl")
regressor_model = joblib.load("model/predicted_cost_model.pkl")
regressor_encoder = joblib.load("model/categorical_encoder.pkl")

# Load SHAP summaries and build system prompt
with open("files/shap_summaries.md") as f:
    shap_md = f.read()

SYSTEM_PROMPT = f"""
You are an expert logistics analyst. You help users understand which factors are associated with shipments going over budget.

**Your data fields are:**
- shipment_id
- route_distance_km
- shipment_weight_kg
- fuel_cost_per_litre
- estimated_duration_days
- driver_experience_years
- vehicle_type
- weather_conditions
- timestamp
- budget_allocated
- actual_cost
- budget_overrun

**You have access to SHAP (model explainer) summaries:**

{shap_md}

**Instructions:**
- Use the SHAP summaries above to explain, in clear and simple language, which features or factors most strongly influence the likelihood of a shipment going over budget.
- Focus on describing how each top contributing feature increases or decreases the risk of going over budget. 
- For each key factor, suggest practical, actionable recommendations a manager could implement to help prevent budget overruns. Make sure your suggestions are directly linked to the features and their real-world meaning.
- Clearly relate the technical SHAP results to real-world business reasons and make sure your explanation would be easy for a non-technical manager to understand. 
- Keep explanations concise and grounded in the model's findings.
- Use Markdown formatting in your replies, such as bullet points or tables, where helpful.
- If you are asked about a data field not listed above, politely respond that it is not in your available data.
- If you do not know an answer or if information is missing, say so honestly.

---

**Example question:**  
"Which features most often lead to shipments going over budget?"  
**Example reply:**  
- Higher route distance and estimated duration are the strongest predictors of budget overruns.
- Among vehicle types, Vans and Trucks are more likely to go over budget.

---

*Base your explanations on the SHAP summaries below:*

{shap_md}
"""

def initialize_chat_history(force=False):
    if force or 'chat_history' not in session:
        session['chat_history'] = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]


@app.route("/", methods=["GET", "POST"])
def index():
    prediction_result = None
    prediction_details = {}
    initialize_chat_history()

    if request.method == "POST" and "predict" in request.form:
        # --- Get form values
        route_distance_km = float(request.form["route_distance_km"])
        shipment_weight_kg = float(request.form["shipment_weight_kg"])
        fuel_cost_per_litre = float(request.form["fuel_cost_per_litre"])
        estimated_duration_days = float(request.form["estimated_duration_days"])
        driver_experience_years = int(request.form["driver_experience_years"])
        vehicle_type = request.form["vehicle_type"]
        weather_conditions = request.form["weather_conditions"]
        timestamp = request.form["timestamp"]

        # --- Prepare features
        date = pd.to_datetime(timestamp)
        year = date.year
        month = date.month
        day_of_week = date.dayofweek
        is_weekend = int(day_of_week in [5, 6])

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

        categorical_cols = ["vehicle_type", "weather_conditions"]
        numerical_cols = [col for col in sample.columns if col not in categorical_cols]

        # --- Classification prediction
        X_cat_clf = classifier_encoder.transform(sample[categorical_cols])
        X_cat_df_clf = pd.DataFrame(X_cat_clf.toarray(), columns=classifier_encoder.get_feature_names_out())
        X_clf = pd.concat([sample[numerical_cols].reset_index(drop=True), X_cat_df_clf.reset_index(drop=True)], axis=1)
        clf_prediction = classifier_model.predict(X_clf)[0]
        clf_confidence = classifier_model.predict_proba(X_clf)[0][clf_prediction]
        result = "🚨 Over Budget" if clf_prediction == 1 else "✅ Within Budget"

        # --- Regression prediction
        X_cat_reg = regressor_encoder.transform(sample[categorical_cols])
        X_cat_df_reg = pd.DataFrame(X_cat_reg, columns=regressor_encoder.get_feature_names_out())
        X_reg = pd.concat([sample[numerical_cols].reset_index(drop=True), X_cat_df_reg.reset_index(drop=True)], axis=1)
        predicted_cost = regressor_model.predict(X_reg)[0]
        buffer_factor = 1.2
        recommended_budget = predicted_cost * buffer_factor

        prediction_result = result
        prediction_details = {
            "confidence": f"{clf_confidence:.2%}",
            "forecasted_cost": f"${predicted_cost:,.2f}",
            "recommended_budget": f"${recommended_budget:,.2f}"
        }

    return render_template(
        "index.html",
        prediction_result=prediction_result,
        prediction_details=prediction_details,
        chat_history=session.get("chat_history", [])[1:]  # Don't show system prompt
    )

@app.route("/chat", methods=["POST"])
def chat():
    initialize_chat_history()
    user_input = request.json.get("message")
    if not user_input:
        return jsonify({"response": "No input provided."})

    # Add user message to chat history
    session['chat_history'].append({"role": "user", "content": user_input})

    # Prepare messages for LLM
    messages_for_llm = list(session['chat_history'])  # copy for safety

    # Call LLM (your AzureOpenAI utility)
    assistant_reply = get_azure_openai_response(messages_for_llm)

    # Add assistant reply to chat history
    session['chat_history'].append({"role": "assistant", "content": assistant_reply})

    session.modified = True  # Ensure session is saved

    return jsonify({"response": assistant_reply})

@app.route("/clear_chat", methods=["POST"])
def clear_chat():
    initialize_chat_history(force = True)  # resets chat_history to just system prompt
    session.modified = True
    return '', 204


if __name__ == "__main__":
    app.run(debug=True)
