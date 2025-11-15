import streamlit as st
import pandas as pd
import numpy as np
import joblib

# App Configuration
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="centered"
)

# Load the saved model and scaler
@st.cache_resource
def load_models():
    try:
        model = joblib.load('fraud_model.pkl')
        scaler = joblib.load('scaler.pkl')
        return model, scaler
    except FileNotFoundError as e:
        st.error(f"⚠️ Model files not found: {e}")
        st.error("Please ensure 'fraud_model.pkl' and 'scaler.pkl' are in the same directory.")
        st.stop()
        return None, None

model, scaler = load_models()

# Custom CSS for better styling
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #FF4B4B;
        color: white;
        font-weight: bold;
        padding: 0.75rem;
        border-radius: 0.5rem;
        border: none;
        font-size: 1.1rem;
    }
    .stButton>button:hover {
        background-color: #FF6B6B;
    }
    .result-box {
        padding: 2rem;
        border-radius: 1rem;
        text-align: center;
        margin: 2rem 0;
        font-size: 1.5rem;
        font-weight: bold;
    }
    .fraud {
        background-color: #FFE5E5;
        color: #D32F2F;
        border: 3px solid #D32F2F;
    }
    .legit {
        background-color: #E8F5E9;
        color: #388E3C;
        border: 3px solid #388E3C;
    }
    </style>
""", unsafe_allow_html=True)

# App Header
st.title("💳 Credit Card Fraud Detection System")
st.markdown("""
    <div style='background-color: #f0f2f6; padding: 1rem; border-radius: 0.5rem; margin-bottom: 2rem;'>
        <p style='margin: 0; color: #555;'>
            This system uses Machine Learning to detect fraudulent credit card transactions.
            Enter the transaction details below to get an instant prediction.
        </p>
    </div>
""", unsafe_allow_html=True)

# Create tabs for better organization
tab1, tab2 = st.tabs(["🔍 Transaction Analysis", "ℹ️ About"])

with tab1:
    # Basic Transaction Details
    st.subheader("📊 Basic Transaction Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        time = st.number_input(
            "⏱️ Time (seconds since first transaction)",
            min_value=0.0,
            value=0.0,
            step=1.0,
            help="Time elapsed since the first transaction in the dataset"
        )
    
    with col2:
        amount = st.number_input(
            "💵 Transaction Amount (USD)",
            min_value=0.0,
            value=100.0,
            step=10.0,
            help="Amount of the transaction in US Dollars"
        )
    
    st.markdown("---")
    
    # PCA Features Section
    st.subheader("🔢 PCA Feature Values (V1–V28)")
    st.markdown("""
        <div style='background-color: #e3f2fd; padding: 0.75rem; border-radius: 0.5rem; margin-bottom: 1rem; border-left: 4px solid #2196F3;'>
            <small style='color: #1565C0;'>ℹ️ These are principal component features from dimensionality reduction. 
            For real transactions, these values are pre-computed. Default values are set to 0.</small>
        </div>
    """, unsafe_allow_html=True)
    
    # Initialize PCA features with defaults
    pca_features = []
    
    # Expandable section for PCA features
    with st.expander("📝 Enter PCA Features (Click to expand)", expanded=False):
        # Create 7 rows with 4 columns each
        for row in range(7):
            cols = st.columns(4)
            for col_idx in range(4):
                feature_num = row * 4 + col_idx + 1
                if feature_num <= 28:
                    with cols[col_idx]:
                        val = st.number_input(
                            f"V{feature_num}",
                            value=0.0,
                            step=0.01,
                            format="%.4f",
                            key=f"v{feature_num}"
                        )
                        pca_features.append(val)
    
    # Ensure we have all 28 features
    while len(pca_features) < 28:
        pca_features.append(0.0)
    
    st.markdown("---")
    
    # Prediction Button
    if st.button("🔍 Analyze Transaction", use_container_width=True):
        with st.spinner("Analyzing transaction..."):
            try:
                # Prepare input data: [Time, V1-V28, Amount]
                input_data = np.array([[time] + pca_features + [amount]])
                
                # Scale the input data
                # Assuming scaler was fitted on all features [Time, V1-V28, Amount]
                scaled_data = scaler.transform(input_data)
                
                # Make prediction
                prediction = model.predict(scaled_data)
                prediction_proba = model.predict_proba(scaled_data)
                
                # Display results
                st.markdown("### 📋 Analysis Results")
                
                if prediction[0] == 1:
                    st.markdown("""
                        <div class='result-box fraud'>
                            🚨 FRAUDULENT TRANSACTION DETECTED!
                        </div>
                    """, unsafe_allow_html=True)
                    st.error("⚠️ This transaction shows characteristics of fraudulent activity.")
                else:
                    st.markdown("""
                        <div class='result-box legit'>
                            ✅ LEGITIMATE TRANSACTION
                        </div>
                    """, unsafe_allow_html=True)
                    st.success("✓ This transaction appears to be legitimate.")
                
                # Show confidence scores
                st.markdown("#### Confidence Scores")
                col1, col2 = st.columns(2)
                
                with col1:
                    st.metric(
                        "Legitimate Probability",
                        f"{prediction_proba[0][0]:.2%}",
                        help="Probability that this is a legitimate transaction"
                    )
                
                with col2:
                    st.metric(
                        "Fraud Probability",
                        f"{prediction_proba[0][1]:.2%}",
                        help="Probability that this is a fraudulent transaction"
                    )
                
                # Transaction Summary
                with st.expander("📊 View Transaction Summary"):
                    st.write("**Transaction Details:**")
                    st.write(f"- Time: {time:.2f} seconds")
                    st.write(f"- Amount: ${amount:.2f}")
                    st.write(f"- Number of PCA features: 28")
                    
            except Exception as e:
                st.error(f"⚠️ An error occurred during prediction: {str(e)}")
                st.info("Please ensure the model and scaler files are properly loaded and compatible.")

with tab2:
    st.subheader("ℹ️ About This System")
    
    st.markdown("""
    ### How It Works
    
    This fraud detection system uses a **Machine Learning Classifier** trained on credit card transaction data.
    The model analyzes various features to determine if a transaction is fraudulent or legitimate.
    
    ### Features Used
    
    - **Time**: Seconds elapsed since the first transaction
    - **Amount**: Transaction amount in USD
    - **V1-V28**: Principal Component Analysis (PCA) features derived from the original transaction data
    
    ### Model Performance
    
    The model has been trained to detect fraudulent patterns while minimizing false positives,
    ensuring legitimate transactions are not unnecessarily flagged.
    
    ### Security Note
    
    🔒 This is a demonstration system. In production environments, additional security measures
    and real-time monitoring would be implemented.
    """)
    
    st.markdown("---")
    st.markdown("""
        <div style='text-align: center; color: #666;'>
            <p>Developed with ❤️ using Streamlit and Machine Learning</p>
            <p><small>© 2025 Credit Card Fraud Detection System</small></p>
        </div>
    """, unsafe_allow_html=True)

# Sidebar with additional information
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/bank-card-back-side.png", width=100)
    st.markdown("### 🛡️ Quick Guide")
    st.markdown("""
    1. Enter transaction time
    2. Enter transaction amount
    3. (Optional) Modify PCA features
    4. Click 'Analyze Transaction'
    5. Review the results
    """)
    
    st.markdown("---")
    st.markdown("### 📈 Statistics")
    st.info("Model ready for predictions")
    
    st.markdown("---")
    st.markdown("### 🆘 Need Help?")
    st.markdown("""
    - Ensure model files are in the same directory
    - Check that all inputs are valid numbers
    - Contact support for technical issues
    """)