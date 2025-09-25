
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------- Load Model & Scaler ----------------- #
try:
    model = joblib.load("vscode_best_model.pkl")
    scaler = joblib.load("vscode_scaler.pkl")
except:
    st.error("⚠️ Could not load model or scaler. Check file names and paths.")
    st.stop()

st.title("Employee Burnout Prediction Tool")

st.markdown("""
This app predicts employee burnout risk using historical HR data.  
Upload a CSV file with employee records to get predictions and insights.  
""")

# ----------------- File Upload ----------------- #
uploaded_file = st.file_uploader("Upload employee data (CSV)", type="csv")

if uploaded_file:
    data = pd.read_csv(uploaded_file)

    # ----------------- Feature Engineering ----------------- #
    # 1. Always create Tenure
    if "Date of Joining" in data.columns:
        data["Date of Joining"] = pd.to_datetime(data["Date of Joining"], errors="coerce")
        data["Tenure"] = (pd.to_datetime("today") - data["Date of Joining"]).dt.days // 365
        data["Tenure"] = data["Tenure"].fillna(0)
    else:
        data["Tenure"] = 0

    # 2. Manual encoding for categorical features
    if "Gender" in data.columns:
        data["Gender"] = data["Gender"].map({"Male": 0, "Female": 1}).fillna(0)

    if "Company Type" in data.columns:
        data["Company Type"] = data["Company Type"].map({"Service": 0, "Product": 1}).fillna(0)

    if "WFH Setup Available" in data.columns:
        data["WFH Setup Available"] = data["WFH Setup Available"].map({"Yes": 1, "No": 0}).fillna(0)

    # 3. Drop irrelevant columns
    X_new = data.drop(columns=['Employee ID', 'Date of Joining', 'Burn Rate'], errors='ignore')

    # 4. Ensure required columns exist
    if hasattr(model, "feature_names_in_"):
        expected_features = list(model.feature_names_in_)
    else:
        # Fallback in case model doesn’t store feature names
        expected_features = [
            'Resource Allocation',
            'Mental Fatigue Score',
            'Designation',
            'Tenure',
            'Gender',
            'Company Type',
            'WFH Setup Available'
        ]

    for col in expected_features:
        if col not in X_new.columns:
            X_new[col] = 0

    # 5. Reorder to match training
    X_new = X_new[expected_features]

    st.write("✅ Columns aligned for prediction:", X_new.columns.tolist())

    # ----------------- Scaling ----------------- #
    num_features = ['Resource Allocation', 'Mental Fatigue Score', 'Designation', 'Tenure']
    try:
        X_new[num_features] = scaler.transform(X_new[num_features])
    except Exception as e:
        st.error(f"Scaling failed. Error: {e}")
        st.stop()

    # ----------------- Predictions ----------------- #
    try:
        predictions = model.predict(X_new)
    except Exception as e:
        st.error(f"Prediction failed. Error: {e}")
        st.stop()

    data['Predicted Burn Rate'] = predictions

    # Show predictions
    st.subheader("Prediction Results (first 10 rows)")
    st.write(data.head(10))

    # Flag high-risk employees
    threshold = 0.7
    high_risk = data[data['Predicted Burn Rate'] > threshold]

    st.subheader(f"⚠️ High-Risk Employees (Burn Rate > {threshold})")
    st.write(high_risk if not high_risk.empty else "No employees flagged as high risk.")

    # ----------------- Visualizations ----------------- #
    st.subheader("Predicted Burnout Distribution")
    fig, ax = plt.subplots()
    sns.histplot(data['Predicted Burn Rate'], bins=20, kde=True, color='teal', ax=ax)
    st.pyplot(fig)

    if "Resource Allocation" in data.columns:
        st.subheader("Workload vs Burnout")
        fig, ax = plt.subplots()
        sns.scatterplot(
            data=data,
            x="Resource Allocation",
            y="Predicted Burn Rate",
            hue="Mental Fatigue Score",
            palette="coolwarm",
            ax=ax
        )
        st.pyplot(fig)

    if "Mental Fatigue Score" in data.columns:
        st.subheader("Fatigue vs Burnout")
        fig, ax = plt.subplots()
        sns.scatterplot(
            data=data,
            x="Mental Fatigue Score",
            y="Predicted Burn Rate",
            hue="Designation",
            palette="Set2",
            ax=ax
        )
        st.pyplot(fig)
