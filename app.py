import streamlit as st
import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

# This line must be inside the script, NOT in the terminal
warnings.filterwarnings("ignore", category=UserWarning)

# 1. PAGE CONFIGURATION
st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon="🏥",
    layout="wide"
)

# 2. DESIGN & BACKGROUND
st.markdown("""
<style>
    /* Main background image */
    [data-testid="stAppViewContainer"] {
        background-image: url("https://images.pexels.com/photos/7653347/pexels-photo-7653347.jpeg?cs=srgb&dl=pexels-pavel-danilyuk-7653347.jpg&fm=jpg");
        background-size: cover;
        background-attachment: fixed;
    }

    /* Makes the main container transparent */
    [data-testid="stVerticalBlock"] {
        background-color: transparent !important;
    }
    
    /* GLOBAL TEXT STYLING - Increased base font size and weight */
    h1, h2, h3, p, span, label, .stMarkdown {
        font-weight: 850 !important; 
        color: #000000 !important; 
        text-shadow: 2px 2px 4px rgba(255,255,255,0.9) !important; /* Stronger glow */
        text-align: left !important;
        line-height: 1.4 !important;
    }

    /* SPECIFIC FONT SIZES - SIGNIFICANTLY INCREASED */
    h1 {
        font-size: 4.5rem !important; /* Huge Header */
        margin-bottom: 10px !important;
    }

    h3 {
        font-size: 2.5rem !important; /* Larger Section Headers */
    }

    /* This targets the text above the sliders */
    .stSlider label p {
        font-size: 1.5rem !important; 
        font-weight: 900 !important;
    }

    /* This targets the sub-info text and warnings */
    .stAlert p {
        font-size: 1.4rem !important;
    }

    /* Results section styling - Larger text for prediction results */
    .stAlert h3 {
        font-size: 2.2rem !important;
        color: #000000 !important;
        text-shadow: none !important;
    }

    /* Makes the status boxes more opaque for better contrast with larger text */
    div[data-testid="stNotification"] {
        background-color: rgba(255, 255, 255, 0.85) !important;
        border-radius: 15px;
        padding: 20px !important;
    }

</style>
""", unsafe_allow_html=True)

# 3. HEADER SECTION (Now Left Aligned by CSS)
st.title("DIABETES PREDICTION SYSTEM") 
st.info("**Automated prediction of Type 2 Diabetes using clinical health attributes.**")

st.markdown("---")

# 4. INPUT INTERFACE
st.subheader("📋 PATIENT DIAGNOSTICS METRICS")
st.write("**Adjust the sliders below to match the patient's diagnostic data.**")

col1, col2 = st.columns(2)
with col1:
    preg = st.slider("**Number of Pregnancies**", 0, 20, 1)
    gluc = st.slider("**Glucose Level (mg/dL)**", 0, 200, 100)
    bp = st.slider("**Blood Pressure (mm Hg)**", 0, 140, 70)
    skin = st.slider("**Skin Thickness (mm)**", 0, 99, 20)
with col2:
    ins = st.slider("**Insulin Level (mu U/ml)**", 0, 850, 80)
    bmi = st.slider("**BMI (Body Mass Index)**", 0.0, 70.0, 25.0, 0.1)
    dpf = st.slider("**Diabetes Pedigree Function**", 0.0, 2.5, 0.47, 0.01)
    age = st.slider("**Patient Age (Years)**", 1, 100, 30)

st.markdown("<br>", unsafe_allow_html=True)

# 5. PREDICTION LOGIC
if st.button("**PREDICT**", type="primary", use_container_width=True):
    try:
        model = joblib.load('diabetes_model.pkl')
        scaler = joblib.load('scaler.pkl')
        
        features = np.array([[preg, gluc, bp, skin, ins, bmi, dpf, age]])
        scaled_features = scaler.transform(features)
        prediction = model.predict(scaled_features)
        
        st.markdown("---")
        if prediction[0] == 1:
            st.error("### **⚠️ Result: High Risk of Type 2 Diabetes**")
            st.warning("**High-risk indicators detected. Early medical consultation is advised.**")
        else:
            st.success("### **✅ Result: Low Risk of Type 2 Diabetes**")
            st.info("**Low-risk status identified. Regular screening is suggested.**")
            
    except Exception as e:
        st.error(f"**Error: {e}**")