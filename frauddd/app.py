import streamlit as st
import pandas as pd
import joblib
import numpy as np
import xgboost as xgb
import requests
import json
import os

# Set page config for a premium feel
st.set_page_config(
    page_title="FinShield | Real-time Fraud Detection",
    page_icon="🛡️",
    layout="wide",
)

# Custom Styling (Dark Mode / Glassmorphism vibes)
st.markdown(
    """
    <style>
    .main-header {
        font-family: 'Outfit', sans-serif;
        background: linear-gradient(135deg, #1A2639 0%, #111E2E 100%);
        padding: 24px;
        border-radius: 12px;
        border: 1px solid #1E2D4A;
        margin-bottom: 24px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.25);
    }
    .main-title {
        color: #00D2FF;
        font-size: 32px;
        font-weight: 700;
        margin: 0;
    }
    .main-subtitle {
        color: #A0AEC0;
        font-size: 14px;
        margin-top: 4px;
        margin-bottom: 0;
    }
    .ai-report {
        background-color: #0B1E36;
        border: 1px solid #00D2FF33;
        padding: 20px;
        border-radius: 10px;
        margin-top: 20px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Load the model
@st.cache_resource
def load_model():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(current_dir, "fraud_model.pkl")
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(current_dir, "fraud_model.pkl")
    return joblib.load(model_path)

try:
    model = load_model()
    model_loaded = True
except Exception as e:
    model_loaded = False
    st.error(f"Error loading model: {e}")

# Sidebar Configuration
st.sidebar.title("⚙️ AI Configuration")

openrouter_key = os.environ.get("OPENROUTER_API_KEY", "")

if openrouter_key:
    st.sidebar.success("🔑 API Key loaded from environment")
else:
    openrouter_key = st.sidebar.text_input(
        "OpenRouter API Key",
        type="password",
        help="Provide your OpenRouter API key to enable AI explanation report."
    )

ai_model = st.sidebar.selectbox(
    "AI Model",
    [
        "google/gemini-2.5-flash",
        "anthropic/claude-3-haiku",
        "openai/gpt-4o-mini",
        "meta-llama/llama-3-8b-instruct:free"
    ],
    index=0
)

# Header Banner
st.markdown(
    """
    <div class="main-header">
        <h1 class="main-title">🛡️ FinShield AI</h1>
        <p class="main-subtitle">Interactive machine learning portal for real-time financial transaction fraud detection</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if model_loaded:
    col1, col2 = st.columns([1, 1.2], gap="large")

    with col1:
        st.subheader("📝 Transaction Parameters")
        
        # 1. Transaction Type
        tx_type = st.selectbox(
            "Transaction Type",
            ["CASH_OUT", "TRANSFER", "PAYMENT", "DEBIT", "CASH_IN"],
            index=0,
            help="Select the transaction type category."
        )

        # 2. Step (Hour of month)
        step = st.slider(
            "Time Step (Hour of Month)", 
            min_value=1, 
            max_value=744, 
            value=24,
            help="1 step represents 1 hour. Range 1 to 744 (31 days simulation)."
        )

        # 3. Amount
        amount = st.number_input(
            "Transaction Amount ($)", 
            min_value=0.0, 
            max_value=100000000.0, 
            value=150000.0, 
            step=1000.0,
            format="%.2f"
        )

        # 4. Sender Balance Details
        st.markdown("### 🧑 Sender Account")
        old_balance_org = st.number_input(
            "Sender Initial Balance ($)", 
            min_value=0.0, 
            value=250000.0, 
            step=1000.0
        )
        # Auto-compute new balance
        suggested_new_balance = max(0.0, old_balance_org - amount)
        new_balance_orig = st.number_input(
            "Sender Balance After Transaction ($)", 
            min_value=0.0, 
            value=suggested_new_balance,
            step=1000.0
        )

        # 5. Recipient Balance Details
        st.markdown("### 🏢 Recipient Account")
        old_balance_dest = st.number_input(
            "Recipient Initial Balance ($)", 
            min_value=0.0, 
            value=0.0, 
            step=1000.0
        )
        # Auto-compute new balance
        suggested_dest_balance = old_balance_dest + amount
        new_balance_dest = st.number_input(
            "Recipient Balance After Transaction ($)", 
            min_value=0.0, 
            value=suggested_dest_balance, 
            step=1000.0
        )

        # 6. Flagged status (usually by system rules if amount > 200,000)
        is_flagged_fraud = st.selectbox(
            "Is System Flagged (> 200k Transfer)?",
            [0, 1],
            index=1 if (amount >= 200000.0 and tx_type == "TRANSFER") else 0,
            help="Indicates if the amount exceeded threshold rules."
        )

    with col2:
        st.subheader("🔮 Fraud Detection Analysis")
        
        # Prepare inputs matching features
        type_cash_out = 1 if tx_type == "CASH_OUT" else 0
        type_debit = 1 if tx_type == "DEBIT" else 0
        type_payment = 1 if tx_type == "PAYMENT" else 0
        type_transfer = 1 if tx_type == "TRANSFER" else 0
        
        features = [
            'step', 'amount', 'oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest',
            'newbalanceDest', 'isFlaggedFraud', 'type_CASH_OUT', 'type_DEBIT',
            'type_PAYMENT', 'type_TRANSFER'
        ]
        
        input_data = pd.DataFrame([{
            'step': step,
            'amount': amount,
            'oldbalanceOrg': old_balance_org,
            'newbalanceOrig': new_balance_orig,
            'oldbalanceDest': old_balance_dest,
            'newbalanceDest': new_balance_dest,
            'isFlaggedFraud': is_flagged_fraud,
            'type_CASH_OUT': type_cash_out,
            'type_DEBIT': type_debit,
            'type_PAYMENT': type_payment,
            'type_TRANSFER': type_transfer
        }])[features]

        # Predict using the booster directly
        try:
            booster = model.get_booster()
            dmat = xgb.DMatrix(input_data)
            probability = float(booster.predict(dmat)[0]) * 100
            prediction = 1 if probability > 50.0 else 0
        except Exception as e:
            st.error(f"Prediction Error: {e}")
            prediction = None

        if prediction is not None:
            if prediction == 1 or probability > 50.0:
                status_color = "#FF4B4B"
                status_text = "🚨 HIGH RISK (FRAUD)"
                status_desc = "This transaction matches patterns commonly associated with fraudulent activity."
            else:
                status_color = "#00E676"
                status_text = "✅ LOW RISK (LEGITIMATE)"
                status_desc = "No anomaly detected. This transaction is likely safe."

            st.markdown(
                f"""
                <div style="background-color: {status_color}22; border: 2px solid {status_color}; padding: 24px; border-radius: 12px; margin-bottom: 24px;">
                    <h2 style="color: {status_color}; margin: 0; font-size: 28px;">{status_text}</h2>
                    <p style="color: #E2E8F0; margin-top: 8px; font-size: 16px;">{status_desc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Metrics
            m_col1, m_col2 = st.columns(2)
            with m_col1:
                st.metric(
                    label="Fraud Probability",
                    value=f"{probability:.2f}%",
                    delta=f"{probability - 50.0:.2f}% vs threshold" if probability > 50.0 else None,
                    delta_color="inverse"
                )
            with m_col2:
                st.metric(label="Decision Threshold", value="50.00%")

            # AI Analysis Section
            st.markdown("---")
            st.subheader("🤖 AI Forensic Report")
            if not openrouter_key:
                st.info("💡 Enter your OpenRouter API Key in the sidebar to generate an AI Forensic Report for this transaction.")
            else:
                if st.button("✨ Generate AI Forensic Analysis", use_container_width=True):
                    with st.spinner("Analyzing transaction patterns with AI..."):
                        # Prompt construction
                        prompt = f"""You are a Senior Financial Forensic Analyst. Review the following transaction and the machine learning model's prediction:
- Transaction Type: {tx_type}
- Amount: ${amount:,.2f}
- Sender Initial Balance: ${old_balance_org:,.2f}
- Sender Balance After Tx: ${new_balance_orig:,.2f}
- Recipient Initial Balance: ${old_balance_dest:,.2f}
- Recipient Balance After Tx: ${new_balance_dest:,.2f}
- ML Model Classification: {status_text} (Probability of fraud: {probability:.2f}%)

Provide a concise, professional, bulleted explanation of why this transaction is flagged or cleared. Highlight specific warning signs (e.g., account emptying, inactive recipient receiving large sums, round dollar amounts, high-risk transfer types) or positive factors indicating legitimacy."""
                        
                        try:
                            headers = {
                                "Authorization": f"Bearer {openrouter_key}",
                                "Content-Type": "application/json",
                            }
                            payload = {
                                "model": ai_model,
                                "messages": [
                                    {"role": "system", "content": "You are a professional financial forensic analyst expert in detecting bank fraud and writing clean reports."},
                                    {"role": "user", "content": prompt}
                                ]
                            }
                            response = requests.post(
                                "https://openrouter.ai/api/v1/chat/completions",
                                headers=headers,
                                data=json.dumps(payload),
                                timeout=20
                            )
                            if response.status_code == 200:
                                res_json = response.json()
                                ai_explanation = res_json['choices'][0]['message']['content']
                                st.markdown(
                                    f"""
                                    <div class="ai-report">
                                        <h4>🔎 Forensic Analyst Findings:</h4>
                                        <div style="color: #E2E8F0; line-height: 1.6;">
                                            {ai_explanation}
                                        </div>
                                    </div>
                                    """,
                                    unsafe_allow_html=True
                                )
                            else:
                                st.error(f"OpenRouter API Error (Status {response.status_code}): {response.text}")
                        except Exception as e:
                            st.error(f"Error calling AI API: {e}")

            # Analysis Breakdown Card
            st.markdown("### 📊 Features Breakdown")
            breakdown_df = pd.DataFrame({
                "Feature": ["Step", "Amount", "Sender Org Bal", "Sender New Bal", "Recipient Org Bal", "Recipient New Bal", "Type"],
                "Value": [step, f"${amount:,.2f}", f"${old_balance_org:,.2f}", f"${new_balance_orig:,.2f}", f"${old_balance_dest:,.2f}", f"${new_balance_dest:,.2f}", tx_type]
            })
            st.dataframe(breakdown_df, use_container_width=True, hide_index=True)

            # Dynamic summary text based on simple heuristics
            if amount > old_balance_org:
                st.warning("⚠️ Transaction amount exceeds sender's available balance (insufficient funds scenario).")
            if tx_type == "TRANSFER" and amount > 200000.0:
                st.info("ℹ️ Large transfer (> $200k) flagged for routing validation.")
            if old_balance_org == amount and old_balance_org > 0 and new_balance_orig == 0:
                st.warning("⚠️ Emptying origin account completely is a common fraud behavior pattern.")

else:
    st.warning("Could not launch analysis interface. Check model load error above.")
