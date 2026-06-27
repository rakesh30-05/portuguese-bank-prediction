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

# ── Custom CSS ────────────────────────────────────────────
st.markdown("""
<style>
    .title-box {
        background: linear-gradient(135deg, #1b5e20, #43a047);
        padding: 30px;
        border-radius: 12px;
        text-align: center;
        margin-bottom: 25px;
    }
    .title-box h1 { color: white; font-size: 2.2rem; margin: 0; }
    .title-box p  { color: #c8e6c9; font-size: 1rem; margin: 5px 0 0 0; }

    .metric-box {
        background: linear-gradient(135deg, #e8f5e9, #c8e6c9);
        border-left: 5px solid #2e7d32;
        padding: 15px 20px;
        border-radius: 10px;
        margin-bottom: 15px;
    }
    .metric-box h3 { color: #1b5e20; margin: 0; font-size: 1.5rem; }
    .metric-box p  { color: #2e7d32; margin: 0; font-size: 0.9rem; }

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

# ── All 53 feature columns ────────────────────────────────
FEATURE_COLS = [
    'age', 'contact', 'duration', 'campaign', 'pdays', 'previous',
    'emp.var.rate', 'cons.price.idx', 'cons.conf.idx', 'euribor3m', 'nr.employed',
    'job_blue-collar', 'job_entrepreneur', 'job_housemaid', 'job_management',
    'job_retired', 'job_self-employed', 'job_services', 'job_student',
    'job_technician', 'job_unemployed', 'job_unknown',
    'marital_married', 'marital_single', 'marital_unknown',
    'education_basic.6y', 'education_basic.9y', 'education_high.school',
    'education_illiterate', 'education_professional.course',
    'education_university.degree', 'education_unknown',
    'default_unknown', 'default_yes',
    'housing_unknown', 'housing_yes',
    'loan_unknown', 'loan_yes',
    'month_aug', 'month_dec', 'month_jul', 'month_jun', 'month_mar',
    'month_may', 'month_nov', 'month_oct', 'month_sep',
    'day_of_week_mon', 'day_of_week_thu', 'day_of_week_tue', 'day_of_week_wed',
    'poutcome_nonexistent', 'poutcome_success'
]

def preprocess(raw):
    df = pd.DataFrame([raw]) if isinstance(raw, dict) else raw.copy()

    # One-hot encode
    df = pd.get_dummies(df)

    # Add missing columns with 0
    for col in FEATURE_COLS:
        if col not in df.columns:
            df[col] = 0

    # Keep only required columns in correct order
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
        age       = st.number_input("Age", min_value=18, max_value=100, value=35)
        job       = st.selectbox("Job", ['admin.','blue-collar','entrepreneur','housemaid',
                                          'management','retired','self-employed','services',
                                          'student','technician','unemployed','unknown'])
        marital   = st.selectbox("Marital Status", ['married','single','divorced','unknown'])
        education = st.selectbox("Education", ['basic.4y','basic.6y','basic.9y','high.school',
                                                'illiterate','professional.course',
                                                'university.degree','unknown'])
        default   = st.selectbox("Has Credit Default?", ['no','yes','unknown'])

    with col2:
        st.markdown("**Financial Information**")
        housing      = st.selectbox("Housing Loan?", ['yes','no','unknown'])
        loan         = st.selectbox("Personal Loan?", ['no','yes','unknown'])
        contact      = st.selectbox("Contact Type", ['cellular','telephone'])
        emp_var_rate = st.number_input("Employment Variation Rate", value=1.1, format="%.2f")
        cons_price   = st.number_input("Consumer Price Index", value=93.99, format="%.3f")
        cons_conf    = st.number_input("Consumer Confidence Index", value=-36.4, format="%.1f")

    with col3:
        st.markdown("**Campaign Information**")
        euribor      = st.number_input("Euribor 3 Month Rate", value=4.857, format="%.3f")
        nr_employed  = st.number_input("Number of Employees", value=5191.0, format="%.1f")
        duration     = st.number_input("Last Call Duration (seconds)", min_value=0, value=200)
        campaign     = st.number_input("No. of Contacts (This Campaign)", min_value=1, value=2)
        pdays        = st.number_input("Days Since Last Contact (999=never)", min_value=0, value=999)
        previous     = st.number_input("No. of Contacts (Previous Campaign)", min_value=0, value=0)
        poutcome     = st.selectbox("Previous Outcome", ['nonexistent','failure','success'])
        month        = st.selectbox("Month", ['jan','feb','mar','apr','may','jun',
                                               'jul','aug','sep','oct','nov','dec'])
        day_of_week  = st.selectbox("Day of Week", ['mon','tue','wed','thu','fri'])

    st.markdown("")
    col_btn = st.columns([1, 2, 1])
    with col_btn[1]:
        predict_btn = st.button("🔍 Predict Subscription", use_container_width=True)

    if predict_btn:
        raw = {
            'age': age, 'job': job, 'marital': marital,
            'education': education, 'default': default,
            'housing': housing, 'loan': loan, 'contact': contact,
            'month': month, 'day_of_week': day_of_week,
            'duration': duration, 'campaign': campaign,
            'pdays': pdays, 'previous': previous, 'poutcome': poutcome,
            'emp.var.rate': emp_var_rate, 'cons.price.idx': cons_price,
            'cons.conf.idx': cons_conf, 'euribor3m': euribor,
            'nr.employed': nr_employed
        }

        processed   = preprocess(raw)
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
    st.info("Upload a CSV with raw columns: age, job, marital, education, default, housing, loan, contact, month, day_of_week, duration, campaign, pdays, previous, poutcome, emp.var.rate, cons.price.idx, cons.conf.idx, euribor3m, nr.employed")

    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.markdown("**Uploaded Data Preview:**")
        st.dataframe(df.head())

        if st.button("🔍 Predict All"):
            try:
                processed     = preprocess(df)
                predictions   = model.predict(processed)
                probabilities = model.predict_proba(processed)[:, 1]

                df['Prediction']  = ['Yes ✅' if p == 1 else 'No ❌' for p in predictions]
                df['Probability'] = [f"{p*100:.2f}%" for p in probabilities]

                st.dataframe(df)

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

                csv = df.to_csv(index=False).encode('utf-8')
                st.download_button("⬇️ Download Results as CSV", csv, "bank_predictions.csv", "text/csv")

            except Exception as e:
                st.error(f"Error: {e}")

# ── Footer ─────────────────────────────────────────────
st.markdown("---")
st.markdown("<center>🏦 Portuguese Bank Marketing Prediction App | Built with LightGBM & Streamlit</center>", unsafe_allow_html=True)