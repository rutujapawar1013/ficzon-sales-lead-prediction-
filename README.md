# FicZon Sales Effectiveness & Lead Prediction

An end-to-end Machine Learning project designed to analyze sales effectiveness and pre-categorize incoming lead quality for FicZon Inc. using historic sales pipelines.

## 📌 Project Overview
FicZon Inc. is an IT solutions provider experiencing a dip in sales due to market maturation. Historically, lead qualification has been a manual process highly reliant on subjective sales staff. This project introduces a predictive pipeline using **Gradient Boosting** and **Random Forest** classifiers to automatically categorize leads as **High Potential** or **Low Potential** immediately upon entry.

---

## 🗃️ Dataset Profile
*   **Total Records:** 7,422 leads
*   **Source:** Remote MySQL Database
*   **Features Used:** `Product_ID`, `Source`, `Mobile`, `EMAIL`, `Sales_Agent`, `Location`, `Delivery_Mode`, and engineered temporal fields (`Month`, `Day_of_Week`, `Hour`).

---

## 🛠️ Data Preprocessing & Strategy
1.  **Target Formulations:** Lead statuses were consolidated into a binary outcome:
    *   **High Potential (Class 1):** `Converted`, `Potential`, `In Progress Positive`.
    *   **Low Potential (Class 0):** `Junk Lead`, `Not Responding`, `Just Enquiry`, `In Progress Negative`, `Lost`, `Long Term`.
    *   *Note:* Active `Open` leads were removed during training to avoid target leakage.
2.  **Imputation:** Handled missing values (over 22% in `Mobile` and `EMAIL`) by categorizing them as `'Unknown'` to retain sample volume.
3.  **Feature Engineering:** Parsed lead generation timestamps to extract operational behaviors (`Month`, `Day_of_Week`, and `Hour`).

---

## 📊 Modeling & Evaluation
We compared a **Random Forest Classifier** against a **Gradient Boosting Classifier**.

### Baseline Performance (0.50 Threshold):
*   **Random Forest:** 76% Accuracy | 38% Recall for High Potential leads.
*   **Gradient Boosting:** 77% Accuracy | 41% Recall for High Potential leads.

### Optimized Decision Threshold (0.33 Threshold):
To avoid missing high-value conversions, we shifted the decision threshold for the Gradient Boosting model from **0.50 to 0.33**. This dramatically improved our model's performance on finding high-value leads:
*   **High Potential Recall:** Increased from **41% to 70%**.
*   **Overall Accuracy:** 74%.

---

## 📁 Saved Artifacts
*   `lead_quality_model.joblib`: The trained Gradient Boosting model, features list, and the optimized classification threshold (0.33).
*   `label_encoders.joblib`: Trained encoders to parse raw categorical feature inputs into numeric formats in production.

---

## 🚀 Quick Start & Production Simulation
To run predictions on new incoming leads using the exported artifacts, execute this Python pipeline:

```python
import joblib
import pandas as pd

# Load artifacts
payload = joblib.load('lead_quality_model.joblib')
encoders = joblib.load('label_encoders.joblib')

model = payload['model']
threshold = payload['optimized_threshold']
features = payload['features']

# Input incoming lead
raw_lead = {
    'Created': '15-11-2018 14:30',
    'Product_ID': '18',
    'Source': 'Website',
    'Mobile': '984XXXXXXX',
    'EMAIL': 'aXXXXXXX@gmail.com',
    'Sales_Agent': 'Sales-Agent-10',
    'Location': 'Unknown',
    'Delivery_Mode': 'Mode-5'
}

df = pd.DataFrame([raw_lead])
df['Created'] = pd.to_datetime(df['Created'], format='%d-%m-%Y %H:%M')
df['Month'] = df['Created'].dt.month
df['Day_of_Week'] = df['Created'].dt.dayofweek
df['Hour'] = df['Created'].dt.hour
df = df.drop(columns=['Created'])

# Apply Label Encoding
for col in encoders.keys():
    df[col] = encoders[col].transform([str(df[col].iloc[0])])[0]

# Run prediction
prob = model.predict_proba(df[features])[0, 1]
prediction = 'HIGH POTENTIAL' if prob >= threshold else 'LOW POTENTIAL'
print(f"Predicted: {prediction} (Probability: {prob:.2%})")
