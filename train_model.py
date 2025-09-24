import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report
)

# Step 1: Load Data
data = pd.read_csv("loan_data.csv")
data.columns = data.columns.str.strip().str.lower()
data.dropna(inplace=True)

# Step 2: Encode Categorical Columns (except target)
categorical_cols = ['education', 'self_employed']
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col].str.strip().str.lower())
    label_encoders[col] = le

# ✅ Step 3: Manually encode target
data['loan_status'] = data['loan_status'].str.strip().str.lower()
data['loan_status'] = data['loan_status'].map({'approved': 0, 'rejected': 1})

# Step 4: Feature Matrix & Scaling
X = data.drop(['loan_id', 'loan_status'], axis=1)
y = data['loan_status']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 5: Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Step 6: Train Model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Step 7: Evaluate
y_pred = model.predict(X_test)

print("\n✅ Model Evaluation:")
print(f"Accuracy:  {accuracy_score(y_test, y_pred):.2f}")
print(f"Precision: {precision_score(y_test, y_pred):.2f}")
print(f"Recall:    {recall_score(y_test, y_pred):.2f}")
print(f"F1 Score:  {f1_score(y_test, y_pred):.2f}")
print(f"ROC AUC:   {roc_auc_score(y_test, y_pred):.2f}")
print("\n📋 Classification Report:\n", classification_report(y_test, y_pred))

# Step 8: Save Model Components
os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/logistic_model.pkl")
joblib.dump(scaler, "model/scaler.pkl")
joblib.dump(label_encoders, "model/label_encoders.pkl")

print("\n💾 All model files saved in /model folder!")
