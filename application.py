# app.py
from flask import Flask, render_template, request, url_for
import joblib
import numpy as np
import os

app = Flask(__name__)

# Paths
MODEL_PATH = "artifacts/model/model.pkl"
SCALER_PATH = "artifacts/processed/scaler.pkl"

# Load Artifacts
if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
else:
    print("❌ Error: Artifacts not found. Please run 'setup_model.py' first.")
    exit()

@app.route('/')
def home():
    return render_template('index.html', result=None)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # 1. Receive Input
        data = [
            float(request.form['Healthcare_Costs']),
            float(request.form['Tumor_Size_mm']),
            float(request.form['Treatment_Type']),
            int(request.form['Diabetes']),
            float(request.form['Mortality_Rate_per_100K'])
        ]
        
        # 2. Preprocess (Scale)
        features = np.array([data])
        scaled_features = scaler.transform(features)

        # 3. Prediction Logic (Probability based)
        # predict_proba returns [[prob_class_0, prob_class_1]]
        probs = model.predict_proba(scaled_features)[0]
        survival_prob = round(probs[1] * 100, 2)  # Chance of Survival (Class 1)

        # 4. Clinical Decision Logic
        if survival_prob >= 75:
            risk_label = "Low Risk / Favorable"
            css_class = "success" # Green
            message = "Patient shows strong survival indicators. Continue standard monitoring."
        elif survival_prob >= 40:
            risk_label = "Moderate Risk"
            css_class = "warning" # Orange
            message = "Caution required. Consider closer follow-up intervals."
        else:
            risk_label = "High Risk / Critical"
            css_class = "danger"  # Red
            message = "High mortality risk detected. Immediate clinical intervention suggested."

        # 5. Prepare Result Object
        result = {
            'probability': survival_prob,
            'risk_label': risk_label,
            'css_class': css_class,
            'message': message
        }

        return render_template('index.html', result=result)

    except Exception as e:
        return render_template('index.html', error=f"System Error: {str(e)}")

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)