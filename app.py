"""
app.py

Streamlit frontend for the e-commerce customer churn predictor.
Collects human-friendly customer info, converts it to the model's
one-hot encoded feature format, calls the Databricks Model Serving
endpoint, and displays the churn risk result.
"""

import streamlit as st

from databricks_client import predict_churn, parse_prediction
from preprocessing import VALID_CITIES, VALID_MEMBERSHIP_TYPES, build_feature_vector

st.set_page_config(page_title="E-commerce Customer Churn Predictor", page_icon="📉")

st.title("E-commerce Customer Churn Predictor")
st.caption(
    "Predict the likelihood that a customer will churn using a machine "
    "learning model deployed on Databricks."
)

st.divider()

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=13, max_value=100, value=30, step=1)
    total_spend = st.number_input(
        "Total Spend ($)", min_value=0.0, value=850.0, step=10.0, format="%.2f"
    )
    items_purchased = st.number_input(
        "Items Purchased", min_value=0, value=12, step=1
    )
    average_rating = st.slider(
        "Average Rating", min_value=1.0, max_value=5.0, value=4.2, step=0.1
    )

with col2:
    discount_applied = st.radio("Discount Applied", ["No", "Yes"], horizontal=True) == "Yes"
    gender = st.radio("Gender", ["Female", "Male"], horizontal=True)
    city = st.selectbox("City", VALID_CITIES)
    membership_type = st.selectbox("Membership Type", VALID_MEMBERSHIP_TYPES)

st.divider()

if st.button("Predict Churn", type="primary", use_container_width=True):
    try:
        feature_row = build_feature_vector(
            age=age,
            total_spend=total_spend,
            items_purchased=items_purchased,
            average_rating=average_rating,
            discount_applied=discount_applied,
            gender=gender,
            city=city,
            membership_type=membership_type,
        )
    except ValueError as e:
        st.error(f"Invalid input: {e}")
        st.stop()

    with st.spinner("Contacting the Databricks model endpoint..."):
        result, error = predict_churn(feature_row)

    if error:
        st.error(error)
        st.stop()

    try:
        predicted_class, churn_probability = parse_prediction(result)
    except ValueError as e:
        st.error(f"Received an unexpected response from the model endpoint: {e}")
        st.stop()

    st.subheader("Customer Churn Prediction")

    if predicted_class == 1:
        st.error("⚠️ HIGH RISK OF CHURN")
    elif predicted_class == 0:
        st.success("✅ LOW RISK OF CHURN")
    else:
        st.warning("The model did not return a recognizable class prediction.")

    if churn_probability is not None:
        pct = churn_probability * 100
        if churn_probability < 0.50:
            risk_level = "LOW"
        elif churn_probability < 0.80:
            risk_level = "MEDIUM"
        else:
            risk_level = "HIGH"

        metric_col1, metric_col2 = st.columns(2)
        metric_col1.metric("Churn Probability", f"{pct:.0f}%")
        metric_col2.metric("Risk Level", risk_level)
        st.progress(min(max(churn_probability, 0.0), 1.0))
    else:
        st.info(
            "This endpoint currently returns a class prediction only, not a probability "
        )

    with st.expander("Feature payload sent to the model"):
        st.json(feature_row)

st.divider()
st.caption(
    "Model: RandomForestClassifier · Served via Databricks Model Serving · "
    "Trained on e-commerce customer data (Silver layer)."
)