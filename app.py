from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import joblib
import os

app = Flask(__name__)
CORS(app)  # Allow requests from any origin

# -------------------------------
# Load Model
# -------------------------------
MODEL_PATH = "hypertension_rf_model.pkl"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("Model file not found!")

model = joblib.load(MODEL_PATH)
expected_features = model.named_steps["preprocessor"].feature_names_in_

# -------------------------------
# Health check
# -------------------------------
@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "API running",
        "message": "Hypertension Prediction Service"
    })

# -------------------------------
# Prediction Endpoint
# -------------------------------
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)

        if not data:
            return jsonify({"error": "No input data provided"}), 400

        # Convert to DataFrame
        input_df = pd.DataFrame([data])

        # Check missing features
        missing = set(expected_features) - set(input_df.columns)
        if missing:
            return jsonify({"error": f"Missing fields: {list(missing)}"}), 400

        # Ensure correct order
        input_df = input_df[expected_features]

        # Predict
        prediction = int(model.predict(input_df)[0])
        probability = float(model.predict_proba(input_df)[0][1])

        # Risk interpretation
        if probability < 0.3:
            risk = "Low Risk"
        elif probability < 0.6:
            risk = "Moderate Risk"
        else:
            risk = "High Risk"

        return jsonify({
            "prediction": prediction,
            "probability": round(probability, 4),
            "risk_level": risk
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# -------------------------------
# Run server
# -------------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)