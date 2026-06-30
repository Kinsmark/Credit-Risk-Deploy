"""
app.py — Credit Risk Scoring Dashboard

Run locally with:
    streamlit run app.py

Requires credit_model.pkl, model_columns.pkl, and model_defaults.pkl
in the same folder (created by train_and_save_model.py).
"""

import streamlit as st
import pandas as pd
import joblib

# ── Page setup ────────────────────────────────────────────────────
st.set_page_config(
    page_title="Credit Risk Scoring",
    page_icon="🏦",
    layout="wide"
)

# ── Load the saved model and metadata (cached so it only loads once) ──
@st.cache_resource
def load_model_files():
    model = joblib.load('credit_model.pkl')
    columns = joblib.load('model_columns.pkl')
    defaults = joblib.load('model_defaults.pkl')
    return model, columns, defaults

model, MODEL_COLUMNS, DEFAULTS = load_model_files()

# ── Header ──────────────────────────────────────────────────────────
st.title("Credit risk scoring")
st.caption(
    "Estimate a loan applicant's probability of default within 2 years. "
    "Built on an XGBoost model trained on 150,000 borrowers, balanced with SMOTE."
)

# ── Sidebar — applicant details ────────────────────────────────────
st.sidebar.header("Applicant details")

age = st.sidebar.slider("Age", min_value=18, max_value=100, value=40)
monthly_income = st.sidebar.number_input(
    "Monthly income ($)", min_value=0.0, max_value=50000.0, value=5000.0, step=100.0
)
debt_ratio = st.sidebar.slider(
    "Debt ratio (debt payments / income)", min_value=0.0, max_value=3.0,
    value=0.35, step=0.01,
    help="Above 1.0 means the applicant owes more than they earn monthly"
)
revolving_utilization = st.sidebar.slider(
    "Revolving credit utilization", min_value=0.0, max_value=1.5,
    value=0.30, step=0.01,
    help="Fraction of available revolving credit currently in use"
)

st.sidebar.divider()
st.sidebar.caption("Payment history")

late_30_59 = st.sidebar.number_input("Times 30–59 days late (last 2 yrs)", min_value=0, max_value=20, value=0)
late_60_89 = st.sidebar.number_input("Times 60–89 days late (last 2 yrs)", min_value=0, max_value=20, value=0)
late_90    = st.sidebar.number_input("Times 90+ days late (last 2 yrs)",   min_value=0, max_value=20, value=0)

st.sidebar.divider()
st.sidebar.caption("Other accounts")

open_credit_lines  = st.sidebar.number_input("Open credit lines / loans", min_value=0, max_value=50, value=8)
real_estate_lines  = st.sidebar.number_input("Real estate loan lines", min_value=0, max_value=20, value=1)
dependents         = st.sidebar.number_input("Number of dependents", min_value=0, max_value=20, value=0)

st.sidebar.divider()
threshold = st.sidebar.slider(
    "Decision threshold", min_value=0.0, max_value=1.0, value=0.40, step=0.05,
    help="Applicants scoring at or above this risk level are flagged REJECT. "
         "0.40 is the cost-optimal threshold found in the original analysis "
         "(missed defaults cost ~40x more than false alarms)."
)

predict_clicked = st.sidebar.button("Score applicant", type="primary", use_container_width=True)

# ── Build the input row, matching training columns exactly ────────
def build_input_row():
    row = DEFAULTS.copy()
    row['Age']                   = age
    row['MonthlyIncome']         = monthly_income
    row['DebtRatio']             = debt_ratio
    row['RevolvingUtilization']  = revolving_utilization
    row['Late30to59Days']        = late_30_59
    row['Late60to89Days']        = late_60_89
    row['Late90Days']            = late_90
    row['OpenCreditLines']       = open_credit_lines
    row['RealEstateLoanLines']   = real_estate_lines
    row['Dependents']            = dependents

    input_df = pd.DataFrame([row])
    # Reorder columns to EXACTLY match training — prevents silent wrong predictions
    input_df = input_df[MODEL_COLUMNS]
    return input_df

# ── Run prediction and display results ─────────────────────────────
if predict_clicked:
    input_df = build_input_row()
    risk_score = model.predict_proba(input_df)[0, 1]
    decision = "REJECT" if risk_score >= threshold else "APPROVE"

    st.subheader("Scoring result")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Default risk score", f"{risk_score*100:.1f}%")
    with col2:
        st.metric("Decision threshold", f"{threshold*100:.0f}%")
    with col3:
        st.metric("Recommended decision", decision)

    # Visual gauge showing score relative to threshold
    st.progress(int(min(risk_score, 1.0)))
    st.caption(
        f"Risk score of {risk_score*100:.1f}% compared against the "
        f"{threshold*100:.0f}% decision threshold."
    )

    if decision == "REJECT":
        st.error(
            f"**REJECT** — risk score ({risk_score*100:.1f}%) is at or above the "
            f"{threshold*100:.0f}% threshold. This applicant has elevated default risk "
            f"based on payment history and debt burden."
        )
    else:
        st.success(
            f"**APPROVE** — risk score ({risk_score*100:.1f}%) is below the "
            f"{threshold*100:.0f}% threshold. This applicant's profile is consistent "
            f"with low default risk."
        )

    st.caption(
        "The threshold slider in the sidebar lets you test how the decision changes "
        "at different risk tolerances. The default value (40%) was chosen in the "
        "original analysis to balance the cost of missed defaults against the cost "
        "of rejecting good borrowers."
    )

    st.divider()

    # ── Feature importance ──────────────────────────────────────────
    st.subheader("What's driving this score")

    importances = pd.Series(
        model.feature_importances_, index=MODEL_COLUMNS
    ).sort_values(ascending=False).head(8)

    st.bar_chart(importances)

    st.caption(
        "These are the features the model relies on most heavily overall. "
        "Late payment history and revolving utilization typically dominate — "
        "both are directly actionable signals for credit officers."
    )

    with st.expander("View raw input data sent to the model"):
        st.dataframe(input_df)

else:
    st.info("Fill in the applicant details on the left, then click **Score applicant**.")

# ── Footer ──────────────────────────────────────────────────────────
st.divider()
st.caption(
    "Model: XGBoost trained on the 'Give Me Some Credit' dataset (Kaggle), "
    "balanced with SMOTE. This is a portfolio demonstration project, not "
    "connected to live applicant data and not a substitute for a real "
    "credit decisioning system."
)
