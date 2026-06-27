import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ── Page Config ───────────────────────────────────────────
st.set_page_config(
    page_title="Portuguese Bank Marketing Prediction",
    page_icon="🏦",
    layout="wide"
)

# ── Custom CSS (Green & White Theme) ──────────────────────
st.markdown("""
<style>
    body { background-color: #f9fafb; }
    .main { background-color: #ffffff; }

    .title-box {
        background: linear-gradient(135deg, #1b5e20, #43a047);
        padding: 30px;
        border-radius: 12px;
        text-align: center;
        margin-bottom: 25px;
    }
    .title-box h1 {
        color: white;
        font-size: 2.2rem;
        margin: 0;
    }
    .title-box p {
        color: #c8e6c9;
        font-size: 1rem;
        margin: 5px 0 0 0;
    }

    .metric-box {
        background: linear-gradient(135deg, #e8f5e9, #c8e6c9);
        border-left: 5px solid #2e7d32;
        padding: 15px 20px;
        border-radius: 10px;
        margin-bottom: 15px;
    }
    .metric-box h3 { color: #1b5e20; margin: 0; font-size: 1.5rem; }
    .metric-box p  { color: #2e7d32; margin: 0; font-size: 0.9rem; }

    .predict-btn > button {
        background: linear-gradient(135deg, #1b5e20, #43a047) !important;
        color: white !important;
        border-radius: 8px !important;
        padding: 10px 30px !important;
        font-size: 1rem !important;
        font-weight: bold !important;
        border: none !important;
        width: 100% !important;
    }

    .result-yes {
        background: linear-gradient(135deg, #e8f5e9, #a5d6a7);
        border: 2px solid #2e7d32;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        font-size: 1.4rem;
        color: #1b5e20;
        font-weight: bold;
        margin-top: 15px;
    }
    .result-no {
        background: linear-gradient(135deg, #ffebee, #ffcdd2);
        border: 2px solid #c62828;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        font-size: 1.4rem;
        color: #b71c1c;
        font-weight: bold;
        margin-top: 15px;
    }

    .section-header {
        background: #e8f5e9;
        border-left: 5px solid #43a047;
        padding: 10px 15px;
        border-radius: 6px;
        color: #1b5e20;
        font-weight: bold;
        font-size: 1.1rem;
        margin: 20px 0 15px 0;
    }

    footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── Load Model ────────────────────────────────────────────
@st.cache_resource
def load_model():
    model  = joblib.load('portuguese_bank_model.pkl')
    scaler = joblib.load('scaler.pkl')
    return model, scaler

model, scaler = load_model()

# ── Feature Columns ───────────────────────────────────────
FEATURE_COLS = [
    'age', 'job', 'marital', 'education', 'default',
    'balance', 'housing', 'loan', 'contact', 'day',
    'month', 'duration', 'campaign', 'pdays', 'previous', 'poutcome'
]

ENCODINGS = {
    'job':       {'admin.':0,'blue-collar':1,'entrepreneur':2,'housemaid':3,
                  'management':4,'retired':5,'self-employed':6,'services':7,
                  'student':8,'technician':9,'unemployed':10,'unknown':11},
    'marital':   {'divorced':0,'married':1,'single':2},
    'education':  {'primary':0,'secondary':1,'tertiary':2,'unknown':3},
    'default':   {'no':0,'yes':1},
    'housing':   {'no':0,'yes':1},
    'loan':      {'no':0,'yes':1},
    'contact':   {'cellular':0,'telephone':1,'unknown':2},
    'month':     {'jan':0,'feb':1,'mar':2,'apr':3,'may':4,'jun':5,
                  'jul':6,'aug':7,'sep':8,'oct':9,'nov':10,'dec':11},
    'poutcome':  {'failure':0,'other':1,'success':2,'unknown':3}
}

def preprocess(df):
    df = df.copy()
    for col, mapping in ENCODINGS.items():
        if col in df.columns:
            df[col] = df[col].map(mapping)
    df = df[FEATURE_COLS]
    df_scaled = scaler.transform(df)
    return df_scaled

# ── Header ────────────────────────────────────────────────
st.markdown("""
<div class="title-box">
    <h1>🏦 Portuguese Bank Marketing Prediction</h1>
    <p>Predict whether a client will subscribe to a term deposit</p>
</div>
""", unsafe_allow_html=True)

# ── Tabs ──────────────────────────────────────────────────
tab1, tab2 = st.tabs(["📋 Single Prediction", "📂 Batch Prediction"])

# ════════════════════════════════════════════════════════
# TAB 1 — SINGLE PREDICTION
# ════════════════════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-header">👤 Enter Client Details</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Personal Information**")
        age      = st.number_input("Age", min_value=18, max_value=100, value=35)
        job      = st.selectbox("Job", list(ENCODINGS['job'].keys()))
        marital  = st.selectbox("Marital Status", list(ENCODINGS['marital'].keys()))
        education = st.selectbox("Education", list(ENCODINGS['education'].keys()))
        default  = st.selectbox("Has Credit Default?", list(ENCODINGS['default'].keys()))

    with col2:
        st.markdown("**Financial Information**")
        balance  = st.number_input("Account Balance (€)", value=1000)
        housing  = st.selectbox("Housing Loan?", list(ENCODINGS['housing'].keys()))
        loan     = st.selectbox("Personal Loan?", list(ENCODINGS['loan'].keys()))
        contact  = st.selectbox("Contact Type", list(ENCODINGS['contact'].keys()))
        duration = st.number_input("Last Call Duration (seconds)", min_value=0, value=200)

    with col3:
        st.markdown("**Campaign Information**")
        day      = st.number_input("Day of Month", min_value=1, max_value=31, value=15)
        month    = st.selectbox("Month", list(ENCODINGS['month'].keys()))
        campaign = st.number_input("No. of Contacts (This Campaign)", min_value=1, value=2)
        pdays    = st.number_input("Days Since Last Contact (-1 = never)", min_value=-1, value=-1)
        previous = st.number_input("No. of Contacts (Previous Campaign)", min_value=0, value=0)
        poutcome = st.selectbox("Previous Campaign Outcome", list(ENCODINGS['poutcome'].keys()))

    st.markdown("")
    col_btn = st.columns([1, 2, 1])
    with col_btn[1]:
        st.markdown('<div class="predict-btn">', unsafe_allow_html=True)
        predict_btn = st.button("🔍 Predict Subscription")
        st.markdown('</div>', unsafe_allow_html=True)

    if predict_btn:
        input_data = pd.DataFrame([{
            'age': age, 'job': job, 'marital': marital,
            'education': education, 'default': default,
            'balance': balance, 'housing': housing, 'loan': loan,
            'contact': contact, 'day': day, 'month': month,
            'duration': duration, 'campaign': campaign,
            'pdays': pdays, 'previous': previous, 'poutcome': poutcome
        }])

        processed   = preprocess(input_data)
        prediction  = model.predict(processed)[0]
        probability = model.predict_proba(processed)[0][1]

        if prediction == 1:
            st.markdown(f"""
            <div class="result-yes">
                ✅ Client Will SUBSCRIBE to Term Deposit<br>
                <span style="font-size:1rem;">Subscription Probability: {probability*100:.2f}%</span>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-no">
                ❌ Client Will NOT Subscribe to Term Deposit<br>
                <span style="font-size:1rem;">Subscription Probability: {probability*100:.2f}%</span>
            </div>""", unsafe_allow_html=True)

        # Metrics
        st.markdown("")
        m1, m2, m3 = st.columns(3)
        with m1:
            st.markdown(f'<div class="metric-box"><h3>{probability*100:.1f}%</h3><p>Subscription Probability</p></div>', unsafe_allow_html=True)
        with m2:
            st.markdown(f'<div class="metric-box"><h3>{"Yes ✅" if prediction==1 else "No ❌"}</h3><p>Prediction Result</p></div>', unsafe_allow_html=True)
        with m3:
            st.markdown(f'<div class="metric-box"><h3>LightGBM</h3><p>Model Used</p></div>', unsafe_allow_html=True)

# ════════════════════════════════════════════════════════
# TAB 2 — BATCH PREDICTION
# ════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-header">📂 Upload CSV for Batch Prediction</div>', unsafe_allow_html=True)

    st.info("Upload a CSV file with columns: age, job, marital, education, default, balance, housing, loan, contact, day, month, duration, campaign, pdays, previous, poutcome")

    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.markdown("**Uploaded Data Preview:**")
        st.dataframe(df.head())

        if st.button("🔍 Predict All"):
            try:
                processed    = preprocess(df)
                predictions  = model.predict(processed)
                probabilities = model.predict_proba(processed)[:, 1]

                df['Prediction']  = ['Yes ✅' if p == 1 else 'No ❌' for p in predictions]
                df['Probability'] = [f"{p*100:.2f}%" for p in probabilities]

                st.markdown("**Prediction Results:**")
                st.dataframe(df)

                # Summary
                total = len(df)
                yes   = sum(predictions)
                no    = total - yes

                c1, c2, c3 = st.columns(3)
                with c1:
                    st.markdown(f'<div class="metric-box"><h3>{total}</h3><p>Total Clients</p></div>', unsafe_allow_html=True)
                with c2:
                    st.markdown(f'<div class="metric-box"><h3>{yes}</h3><p>Will Subscribe ✅</p></div>', unsafe_allow_html=True)
                with c3:
                    st.markdown(f'<div class="metric-box"><h3>{no}</h3><p>Will Not Subscribe ❌</p></div>', unsafe_allow_html=True)

                # Download
                csv = df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="⬇️ Download Results as CSV",
                    data=csv,
                    file_name="bank_predictions.csv",
                    mime="text/csv"
                )
            except Exception as e:
                st.error(f"Error: {e}")

# ── Footer ────────────────────────────────────────────────
st.markdown("---")
st.markdown("<center>🏦 Portuguese Bank Marketing Prediction App | Built with LightGBM & Streamlit</center>", unsafe_allow_html=True)