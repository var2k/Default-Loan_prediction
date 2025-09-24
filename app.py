from flask import Flask, request, jsonify, render_template, send_file, redirect, url_for, flash, session
import pandas as pd
import numpy as np
import joblib
import os
import csv
import sqlite3

app = Flask(__name__)
app.secret_key = "your_secret_key"

# Load ML model and encoders
model = joblib.load('model/logistic_model.pkl')
scaler = joblib.load('model/scaler.pkl')
label_encoders = joblib.load('model/label_encoders.pkl')

# CSV export path
EXPORT_PATH = "loan_reviews_export.csv"

# ================== DATABASE ==================
def get_db():
    conn = sqlite3.connect("users.db")
    conn.row_factory = sqlite3.Row
    return conn

# Initialize Users table
def init_db():
    conn = get_db()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fullname TEXT,
            email TEXT UNIQUE,
            phone TEXT,
            city TEXT,
            state TEXT,
            zip TEXT,
            aadhaar TEXT,
            pancard TEXT,
            username TEXT UNIQUE,
            password TEXT
        )
    """)
    conn.commit()
    conn.close()

init_db()

# ================== EXPORT FILE ==================
def initialize_export_file():
    if not os.path.exists(EXPORT_PATH):
        with open(EXPORT_PATH, mode='w', encoding='utf-8', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([
                'fullname', 'email', 'phone', 'education', 'self_employed', 'no_of_dependents',
                'income_annum', 'loan_amount', 'loan_term', 'cibil_score',
                'residential_assets_value', 'commercial_assets_value',
                'luxury_assets_value', 'bank_asset_value',
                'prediction', 'probability'
            ])

initialize_export_file()

# ================== ROUTES ==================

@app.route('/')
def home():
    return render_template('index.html')

# -------- REGISTER --------
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == "POST":
        try:
            user_data = (
                request.form.get('fullname'),
                request.form.get('email'),
                request.form.get('phone'),
                request.form.get('city'),
                request.form.get('state'),
                request.form.get('zip'),
                request.form.get('aadhaar'),
                request.form.get('pancard'),
                request.form.get('username'),
                request.form.get('password'),
            )

            conn = get_db()
            conn.execute("""
                INSERT INTO users (fullname, email, phone, city, state, zip, aadhaar, pancard, username, password)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, user_data)
            conn.commit()
            conn.close()

            flash("Registration successful! Please login.")
            return redirect(url_for("login"))
        except Exception as e:
            return f"Error: {str(e)}", 500
    return render_template("register.html")

# -------- LOGIN --------
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        conn = get_db()
        user = conn.execute("SELECT * FROM users WHERE username=? AND password=?", (username, password)).fetchone()
        conn.close()

        if user:
            session["user"] = username
            return redirect(url_for("home"))
        else:
            flash("Invalid credentials")
            return redirect(url_for("login"))
    return render_template("login.html")

# -------- FORGOT PASSWORD --------
@app.route("/forgot_password", methods=["GET", "POST"])
def forgot_password():
    if request.method == "POST":
        email = request.form["email"]

        conn = get_db()
        user = conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
        conn.close()

        if user:
            return render_template("reset_password.html", email=email)
        else:
            flash("Email not found!")
            return redirect(url_for("forgot_password"))
    return render_template("forgot_password.html")

# -------- RESET PASSWORD --------
@app.route("/reset_password", methods=["POST"])
def reset_password():
    email = request.form["email"]
    new_password = request.form["new_password"]

    conn = get_db()
    conn.execute("UPDATE users SET password = ? WHERE email = ?", (new_password, email))
    conn.commit()
    conn.close()

    flash("Password updated successfully! Please login.")
    return redirect(url_for("login"))

# -------- SAFE CONVERTERS --------
def safe_int(value, default=0):
    try:
        return int(value)
    except:
        return default

def safe_float(value, default=0.0):
    try:
        return float(value)
    except:
        return default

# -------- PREDICT --------
@app.route('/predict', methods=['POST'])
def predict():
    try:
        form = request.form
        input_data = {
            'no_of_dependents': safe_int(form.get('no_of_dependents')),
            'education': form.get('education', '').strip().lower(),
            'self_employed': form.get('self_employed', '').strip().lower(),
            'income_annum': safe_float(form.get('income_annum')),
            'loan_amount': safe_float(form.get('loan_amount')),
            'loan_term': safe_float(form.get('loan_term')),
            'cibil_score': safe_float(form.get('cibil_score')),
            'residential_assets_value': safe_float(form.get('residential_assets_value')),
            'commercial_assets_value': safe_float(form.get('commercial_assets_value')),
            'luxury_assets_value': safe_float(form.get('luxury_assets_value')),
            'bank_asset_value': safe_float(form.get('bank_asset_value')),
        }

        # Label encode
        for col in ['education', 'self_employed']:
            le = label_encoders[col]
            val = input_data[col]
            if val not in le.classes_:
                return jsonify({'error': f"Invalid value '{val}' for '{col}'"}), 400
            input_data[col] = le.transform([val])[0]

        df = pd.DataFrame([input_data])
        df_scaled = scaler.transform(df)

        prediction = model.predict(df_scaled)[0]
        probability = model.predict_proba(df_scaled)[0][1]
        verdict = "Approved" if prediction == 0 else "Rejected"

        # Save to CSV
        new_row = [
            form.get('fullname'), form.get('email'), form.get('phone'),
            form.get('education'), form.get('self_employed'), form.get('no_of_dependents'),
            form.get('income_annum'), form.get('loan_amount'), form.get('loan_term'), form.get('cibil_score'),
            form.get('residential_assets_value'), form.get('commercial_assets_value'),
            form.get('luxury_assets_value'), form.get('bank_asset_value'),
            verdict, round(probability, 2)
        ]

        with open(EXPORT_PATH, mode='a', encoding='utf-8', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(new_row)

        return jsonify({
            'prediction': verdict,
            'probability': round(probability, 2)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# -------- EXPORT --------
@app.route('/export')
def export():
    try:
        if not os.path.exists(EXPORT_PATH):
            return "No data to export", 400
        return send_file(EXPORT_PATH, as_attachment=True)
    except Exception as e:
        return f"Export failed: {str(e)}", 500

# -------- VISUALIZE --------
@app.route('/visualize')
def visualize():
    try:
        df = pd.read_csv(EXPORT_PATH, on_bad_lines='skip')
        df.columns = df.columns.str.strip().str.lower()

        status_counts = df['prediction'].value_counts().to_dict()

        if 'education' in df.columns:
            df['education'] = df['education'].str.strip().str.lower()
            education_counts = df['education'].value_counts().to_dict()
        else:
            education_counts = {}

        return render_template("visualize.html",
                               status_counts=status_counts,
                               education_counts=education_counts)
    except Exception as e:
        return f"Visualization Error: {str(e)}", 500

if __name__ == '__main__':
    app.run(debug=True)
