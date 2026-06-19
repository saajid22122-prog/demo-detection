# FinShield AI 🛡️

An interactive Machine Learning web portal for real-time financial transaction fraud detection, powered by Streamlit, XGBoost, and LLM-based AI Forensic Analysis.

## 🚀 Features
- **Real-time Prediction**: Classifies transactions as Legitimate or High Risk instantly using a trained XGBoost model.
- **Explainable AI**: Integrates with OpenRouter to generate natural-language forensic reports detailing specific flags.
- **Interactive UI**: Slider and numeric inputs to simulate various transaction scenarios.
- **Secure by Design**: Safely reads API credentials from local environment variables to prevent leakage.

## 🛠️ Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd fraud
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up your environment variables (Required for AI Forensic Reports):**
   Add your OpenRouter API Key to your environment variables:
   ```bash
   # On macOS / Linux (add to ~/.bashrc or ~/.zshrc for persistence)
   export OPENROUTER_API_KEY="your-openrouter-api-key-here"
   ```

4. **Run the Streamlit application:**
   ```bash
   streamlit run frauddd/app.py
   ```

## 📊 Sample Scenarios to Test

### 🚨 Scenario 1: High Risk (Classic Fraud)
- **Transaction Type:** `TRANSFER`
- **Amount:** `250,000.00`
- **Sender Initial Balance:** `250,000.00`
- **Sender Balance After:** `0.00`
- **Recipient Initial Balance:** `0.00`
- **Is System Flagged:** `1`

### ✅ Scenario 2: Legitimate Transfer (Low Risk)
- **Transaction Type:** `TRANSFER`
- **Amount:** `5,000.00`
- **Sender Initial Balance:** `150,000.00`
- **Sender Balance After:** `145,000.00`
- **Recipient Initial Balance:** `300,000.00`
- **Is System Flagged:** `0`
