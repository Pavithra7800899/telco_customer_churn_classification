import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide",
)

MODEL_PATH = os.path.join("models", "churn_pipeline.joblib")

REQUIRED_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)


model = load_model()

st.title("📊 Telco Customer Churn Prediction App")
st.write(
    "Predict whether a telecom customer is likely to cancel their subscription "
    "using an end-to-end Scikit-Learn Random Forest pipeline."
)

if model is None:
    st.error("Model file not found! Please run `python train.py` first to generate `models/churn_pipeline.joblib`.")
    st.stop()

tab1, tab2 = st.tabs(["Single Customer Prediction", "Batch CSV Prediction"])

with tab1:
    st.subheader("Enter Customer Details")

    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior = st.selectbox("Senior Citizen", ["No", "Yes"])
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["No", "Yes"])
        tenure = st.slider("Tenure (Months)", min_value=0, max_value=72, value=12)
        contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])

    with col2:
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
        internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
        online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
        online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
        device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])

    with col3:
        tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
        paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=70.0)
        total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=float(tenure * monthly_charges))

    if st.button("Predict Churn Risk", type="primary"):
        input_df = pd.DataFrame(
            [
                {
                    "gender": gender,
                    "SeniorCitizen": senior,
                    "Partner": partner,
                    "Dependents": dependents,
                    "tenure": tenure,
                    "PhoneService": phone_service,
                    "MultipleLines": multiple_lines,
                    "InternetService": internet_service,
                    "OnlineSecurity": online_security,
                    "OnlineBackup": online_backup,
                    "DeviceProtection": device_protection,
                    "TechSupport": tech_support,
                    "StreamingTV": streaming_tv,
                    "StreamingMovies": streaming_movies,
                    "Contract": contract,
                    "PaperlessBilling": paperless_billing,
                    "PaymentMethod": payment_method,
                    "MonthlyCharges": monthly_charges,
                    "TotalCharges": total_charges,
                }
            ]
        )

        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0][1]

        st.divider()
        if prediction == 1:
            st.error(f"⚠️ **High Churn Risk** (Churn Probability: {probability:.1%})")
        else:
            st.success(f"✅ **Low Churn Risk — Customer Likely to Stay** (Churn Probability: {probability:.1%})")

with tab2:
    st.subheader("Upload Customer CSV File")
    st.write("Upload a CSV containing customer records to generate churn predictions in bulk.")

    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)

        missing_cols = [col for col in REQUIRED_COLUMNS if col not in batch_df.columns]
        if missing_cols:
            st.error(f"Uploaded CSV is missing required columns: {', '.join(missing_cols)}")
        else:
            clean_df = batch_df[REQUIRED_COLUMNS].copy()
            clean_df["TotalCharges"] = pd.to_numeric(clean_df["TotalCharges"], errors="coerce")
            clean_df["TotalCharges"] = clean_df["TotalCharges"].fillna(clean_df["TotalCharges"].median())

            if clean_df["SeniorCitizen"].isin([0, 1]).all():
                clean_df["SeniorCitizen"] = clean_df["SeniorCitizen"].map({1: "Yes", 0: "No"})

            preds = model.predict(clean_df)
            probs = model.predict_proba(clean_df)[:, 1]

            results_df = batch_df.copy()
            results_df["Predicted_Churn"] = ["Yes" if p == 1 else "No" for p in preds]
            results_df["Churn_Probability"] = (probs * 100).round(2)

            st.success(f"Processed {len(results_df)} records successfully.")
            st.dataframe(results_df.head(20), use_container_width=True)

            csv_output = results_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Predictions CSV",
                data=csv_output,
                file_name="churn_predictions.csv",
                mime="text/csv")
        