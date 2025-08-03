import streamlit as st
import numpy as np
import joblib
import time

# Load the model
model = joblib.load("Farm_Irrigation_System.pkl")

st.set_page_config(page_title="Smart Irrigation System", layout="centered", page_icon="🚜")

# Tabs for navigation
tab1, tab2 = st.tabs(["📊 Predict", "ℹ️ About"])

with tab1:
    st.title("🚜 Smart Irrigation System Dashboard")
    st.markdown("### Enter sensor readings to predict **parcel-wise irrigation status**.")

    st.header("🌱 Sensor Inputs (Scaled 0 to 1)")
    feature_names = [f'Sensor {i+1}' for i in range(20)]
    input_data = []

    cols = st.columns(2)
    for i, name in enumerate(feature_names):
        with cols[i % 2]:
            val = st.slider(name, 0.0, 1.0, 0.5, 0.01)
            input_data.append(val)

    if st.button("💧 Predict Irrigation Need"):
        with st.spinner("Predicting... Please wait..."):
            X_input = np.array(input_data).reshape(1, -1)
            time.sleep(1)  # simulate load
            prediction = model.predict(X_input)[0]

        st.success("✅ Prediction Complete!")
        st.subheader("📌 Parcel-wise Irrigation Status")

        # Color-coded boxes for each parcel
        for i, status in enumerate(prediction):
            color = "green" if status == 1 else "red"
            label = f"🟢 ON" if status == 1 else f"🔴 OFF"
            st.markdown(
                f"<div style='background-color:{color}; padding:10px; border-radius:10px; margin-bottom:5px;'>"
                f"<strong>Parcel {i+1}:</strong> {label}</div>", unsafe_allow_html=True
            )

        st.markdown("---")
        

with tab2:
    st.title("ℹ️ About This System")
    st.markdown("""
    **Smart Irrigation System** uses sensor data and machine learning to decide whether each farm parcel needs irrigation or not.
    
    **Technologies Used:**
    - Machine Learning (`sklearn`)
    - Streamlit for UI
    - Joblib for model loading

    **Sensor Inputs:** Could be moisture, temperature, pH, etc., all scaled between 0 and 1.

    📘 Model: You can retrain using any classifier like `RandomForest`, `XGBoost`, etc.
    """)
    st.markdown("---")
    st.caption("Created by Chanchal Sharma | EDUNET_SKILL4FUTURE_AICTE INTERNSHIP 2025 🚀")
