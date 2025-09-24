from flask import Flask, request, jsonify
import pandas as pd
import joblib
import numpy as np

app = Flask(__name__)

# Load ML components
model = joblib.load('model/logistic_model.pkl')
scaler = joblib.load('model/scaler.pkl')
label_encoders = joblib.load('model/label_encoders.pkl')

# Prediction data store (used in /export and /visualize)
loan_reviews = []

# Expected input feature order
FEATURE_COLUMNS = [
    'no_of_dependents', 'education', 'self_employed', 'income_annum',
    'loan_amount', 'loan_term', 'cibil_score',
    'residential_assets_value', 'commercial_assets_value',
    'luxury_assets_value', 'bank_asset_value'
]

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Step 1: Get form inputs
        form_data = request.form.to_dict()
        print("➡️ Raw Input Data:", form_data)

        # Step 2: Convert data types with validation
        input_data = {
            'no_of_dependents': int(form_data.get('no_of_dependents', 0)),
            'education': form_data.get('education', '').strip().lower(),
            'self_employed': form_data.get('self_employed', '').strip().lower(),
            'income_annum': float(form_data.get('income_annum', 0)),
            'loan_amount': float(form_data.get('loan_amount', 0)),
            'loan_term': float(form_data.get('loan_term', 0)),
            'cibil_score': float(form_data.get('cibil_score', 0)),
            'residential_assets_value': float(form_data.get('residential_assets_value', 0)),
            'commercial_assets_value': float(form_data.get('commercial_assets_value', 0)),
            'luxury_assets_value': float(form_data.get('luxury_assets_value', 0)),
            'bank_asset_value': float(form_data.get('bank_asset_value', 0)),
        }

        # Step 3: Validate CIBIL score range
        if not (300 <= input_data['cibil_score'] <= 900):
            return jsonify({'error': 'CIBIL score must be between 300 and 900'}), 400

        # Step 4: Encode categorical features
        for col in ['education', 'self_employed']:
            le = label_encoders[col]
            val = input_data[col]
            if val not in le.classes_:
                return jsonify({'error': f"Invalid value '{val}' for '{col}'. Allowed: {list(le.classes_)}"}), 400
            input_data[col] = le.transform([val])[0]

        # Step 5: Create DataFrame for prediction
        df = pd.DataFrame([[input_data[col] for col in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)

        # Step 6: Scale input
        df_scaled = scaler.transform(df)

        # Step 7: Predict
        risk_score = model.predict_proba(df_scaled)[0][1]
        prediction_label = 'Approved ✅' if risk_score < 0.5 else 'Rejected ❌'

        # Step 8: Store for export and visualization
        form_data["prediction"] = prediction_label
        form_data["probability"] = round(risk_score, 2)
        loan_reviews.append(form_data)

        # Step 9: Return prediction
        return jsonify({
            'prediction': prediction_label,
            'probability': round(risk_score, 2)
        })

    except Exception as e:
        print("❌ Error during prediction:", str(e))
        return jsonify({'error': str(e)}), 500

# Run app
if __name__ == '__main__':
    app.run(debug=True)
