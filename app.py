import streamlit as st
import joblib
import pandas as pd

# Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊"
)

# Load saved files
model = joblib.load("models/churn_model.pkl")
preprocessor = joblib.load("models/preprocessor.pkl")
threshold = joblib.load("models/threshold.pkl")
shap_explainer = joblib.load("models/shap_explainer.pkl")

# App heading
st.title("📊 Customer Churn Prediction")

st.markdown("""
### Customer Retention Intelligence

This application uses Machine Learning to predict whether a
telecom customer is likely to leave the company.

Enter customer information below to:

- Predict customer churn.
- Estimate the probability of churn.
- Understand which features influence the prediction using SHAP.
""")

st.info(
    "This project uses Logistic Regression with a selected "
    "prediction threshold of 30%."
)

# Create customer form
st.divider()
with st.form("customer_form"):

    st.header("1. Numerical Information")

    senior_citizen = st.selectbox(
        "Senior Citizen",
        [0, 1]
    )

    tenure = st.number_input(
        "Tenure (months)",
        min_value=0,
        max_value=72,
        value=12
    )

    monthly_charges = st.number_input(
        "Monthly Charges",
        min_value=18.25,
        max_value=118.75,
        value=70.0
    )

    total_charges = st.number_input(
        "Total Charges",
        min_value=0.0,
        max_value=8684.8,
        value=840.0
    )

    st.header("2. Customer Information")

    gender = st.selectbox("Gender", ["Female", "Male"])

    partner = st.selectbox("Partner", ["Yes", "No"])

    dependents = st.selectbox("Dependents", ["Yes", "No"])

    phone_service = st.selectbox(
        "Phone Service",
        ["Yes", "No"]
    )

    multiple_lines = st.selectbox(
        "Multiple Lines",
        ["No phone service", "No", "Yes"]
    )

    internet_service = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )

    online_security = st.selectbox(
        "Online Security",
        ["No internet service", "No", "Yes"]
    )

    online_backup = st.selectbox(
        "Online Backup",
        ["No internet service", "No", "Yes"]
    )

    device_protection = st.selectbox(
        "Device Protection",
        ["No internet service", "No", "Yes"]
    )

    tech_support = st.selectbox(
        "Tech Support",
        ["No internet service", "No", "Yes"]
    )

    streaming_tv = st.selectbox(
        "Streaming TV",
        ["No internet service", "No", "Yes"]
    )

    streaming_movies = st.selectbox(
        "Streaming Movies",
        ["No internet service", "No", "Yes"]
    )

    contract = st.selectbox(
        "Contract",
        ["Month-to-month", "One year", "Two year"]
    )

    paperless_billing = st.selectbox(
        "Paperless Billing",
        ["Yes", "No"]
    )

    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

    submit_button = st.form_submit_button(
        "Submit Customer Information"
    )

    if submit_button:

        # Create a DataFrame using customer information
        customer_data = pd.DataFrame([{
            "SeniorCitizen": senior_citizen,
            "tenure": tenure,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
            "gender": gender,
            "Partner": partner,
            "Dependents": dependents,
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
            "PaymentMethod": payment_method
        }])

        st.success("Customer information submitted successfully!")

        st.subheader("Customer Data")
        st.dataframe(customer_data)

        # Transform customer data
        customer_processed = preprocessor.transform(customer_data)

        # Calculate churn probability
        churn_probability = model.predict_proba(
            customer_processed
        )[:, 1][0]

        # Apply the selected threshold
        if churn_probability >= threshold:
            prediction = "Yes"
        else:
            prediction = "No"

        # Display prediction
        st.divider()
        st.header("3. Customer Churn Results")
        st.subheader("Churn Prediction")

        if prediction == "Yes":
            st.error("This customer is likely to churn!")
        else:
            st.success("This customer is unlikely to churn!")

        # Display churn probability
        st.metric(
            label="Churn Probability",
            value=f"{churn_probability * 100:.2f}%"
        )
        st.caption(
        "This percentage represents the model's estimated probability "
        "that the customer will churn."
       )

        # Visual probability bar
        st.progress(float(churn_probability))

        # Calculate SHAP values for this customer
        customer_shap_values = shap_explainer(customer_processed)

        # Get feature names
        feature_names = preprocessor.get_feature_names_out()

        # Create SHAP explanation table
        shap_df = pd.DataFrame({
            "Feature": feature_names,
            "SHAP Value": customer_shap_values.values[0]
        })
        # Make feature names easier to understand
        shap_df["Feature"] = (
            shap_df["Feature"]
            .str.replace("num__", "", regex=False)
            .str.replace("cat__", "", regex=False)
            .str.replace("InternetService", "Internet Service", regex=False)
            .str.replace("OnlineSecurity", "Online Security", regex=False)
            .str.replace("OnlineBackup", "Online Backup", regex=False)
            .str.replace("DeviceProtection", "Device Protection", regex=False)
            .str.replace("TechSupport", "Tech Support", regex=False)
            .str.replace("StreamingTV", "Streaming TV", regex=False)
            .str.replace("StreamingMovies", "Streaming Movies", regex=False)
            .str.replace("PaperlessBilling", "Paperless Billing", regex=False)
            .str.replace("_", " - ", regex=False)
        )

        # Calculate absolute SHAP values
        shap_df["Absolute SHAP"] = shap_df["SHAP Value"].abs()

        # Explain the direction of each feature's influence
        shap_df["Influence"] = shap_df["SHAP Value"].apply(
            lambda value: "Towards Churn" if value > 0
            else "Away from Churn" if value < 0
            else "No Influence"
        )

        # Sort features by importance
        shap_df = shap_df.sort_values(
            by="Absolute SHAP",
            ascending=False
        )

        # Display top 10 features
        st.subheader("Why did the model make this prediction?")

        st.write("Top 10 features influencing this customer's prediction:")

        st.dataframe(shap_df.head(10))
        
        # Display feature influence chart
        st.subheader("Feature Influence Chart")
        chart_data = (
            shap_df.head(10)
            .set_index("Feature")[["Absolute SHAP"]]
        )

        # st.bar_chart(chart_data)
        st.bar_chart(
            chart_data,
            horizontal=True,
            height=450
        )

    st.divider()

    st.caption(
        "Disclaimer: Predictions are estimates generated by a "
        "Machine Learning model. They are not guarantees of future "
        "customer behavior. SHAP explanations show feature "
        "influences, not cause-and-effect relationships."
    )