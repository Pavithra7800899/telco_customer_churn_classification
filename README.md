# Telco Customer Churn Prediction Web App

An end-to-end Machine Learning classification web application built with **Scikit-Learn** and **Streamlit** to predict telecom customer churn.

## Features
- **Automated Preprocessing Pipeline:** Handles missing values, scales numerical features, and one-hot encodes categorical attributes using `ColumnTransformer`.
- **Interactive Single Prediction:** Real-time churn probability calculator for individual customer profiles.
- **Batch CSV Scoring:** Upload a CSV file of customer records and download predictions.

## Run Locally
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Train the model:
   ```bash
   python train.py
   ```
3. Launch the web app:
   ```bash
   streamlit run app.py
   ```
