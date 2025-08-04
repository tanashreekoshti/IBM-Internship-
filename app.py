import streamlit as st
import pandas as pd
import numpy as np
import joblib

# === Streamlit Page Configuration ===
st.set_page_config(page_title="PMGSY Scheme Classifier", layout="wide")

# === Page Styling ===
st.markdown("""
    <style>
        .stApp {
            background: linear-gradient(to right, #FFFDE4, #005AA7);
        }
        .title {
            text-align: center;
            font-size: 36px;
            font-weight: bold;
            color: #004d40;  /* Deep teal green */
        }
        .subtitle {
            text-align: center;
            font-size: 20px;
            color: #00695c;  /* Slightly lighter teal */
            margin-bottom: 30px;
        }
        h2, .stMarkdown, .stText, .stDownloadButton button {
            color: black !important;
        }
        footer, footer * {
            color: black !important;
        }
    </style>
""", unsafe_allow_html=True)

# === Title ===
st.markdown("""
    <div class='title'>🚧 PMGSY Scheme Classifier</div>
    <div class='subtitle'>Predict the scheme type based on project attributes</div>
""", unsafe_allow_html=True)

# === Load Trained Model and Label Encoder ===
model = joblib.load("pmgsy_model.pkl")
le = joblib.load("label_encoder.pkl")

# === Upload CSV ===
st.sidebar.header("Upload Input CSV")
uploaded_file = st.sidebar.file_uploader("Choose a CSV file", type=["csv"])

if uploaded_file is not None:
    df_input = pd.read_csv(uploaded_file)

    st.subheader("🔍 Uploaded Data Preview")
    st.dataframe(df_input.head())

    # === Preprocessing ===
    df_processed = df_input.copy()

    # Fill missing numeric values
    for col in df_processed.select_dtypes(include=[np.number]).columns:
        df_processed[col].fillna(df_processed[col].mean(), inplace=True)

    # Encode categorical variables
    categorical_cols = df_processed.select_dtypes(include='object').columns
    for col in categorical_cols:
        df_processed[col] = df_processed[col].astype(str).astype('category').cat.codes

    # Drop target column if present
    if 'PMGSY_SCHEME' in df_processed.columns:
        df_processed.drop('PMGSY_SCHEME', axis=1, inplace=True)

    # === Predict ===
    try:
        predictions = model.predict(df_processed)
        df_input['Predicted_PMGSY_SCHEME'] = predictions
        df_input['Predicted_PMGSY_SCHEME_Label'] = le.inverse_transform(predictions)

        st.subheader("📊 Prediction Results")
        st.dataframe(df_input[['Predicted_PMGSY_SCHEME', 'Predicted_PMGSY_SCHEME_Label']].head())

        # === Download Results ===
        csv_output = df_input.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Results as CSV",
            data=csv_output,
            file_name="pmgsy_predictions.csv",
            mime="text/csv"
        )

    except Exception as e:
        st.error(f"Prediction failed: {str(e)}")

else:
    st.info("Upload a CSV file from the sidebar to get started.")

# === Footer ===
st.markdown("---")
st.markdown("Prepared for the *AICTE Internship Cycle 2 by S4F*")
