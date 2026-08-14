import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import shap

risk_data = pd.read_csv(
    "customer_business_intelligence.csv",
    index_col=0
)

# Customer IDs are alphanumeric, e.g. 7590-VHVEG
risk_data.index = risk_data.index.astype(str)
# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Telecom Churn Intelligence",
    page_icon="📊",
    layout="wide"
)

# ============================================================
# LOAD DATA
# ============================================================

@st.cache_data
def load_data():
    return pd.read_csv("customer_business_intelligence.csv")


df = load_data()

# ============================================================
# TITLE
# ============================================================

st.title("📊 Telecom Churn Intelligence")

st.markdown(
    """
    ### AI-Powered Customer Churn Prediction and Retention System
    Analyze customer churn risk, customer personas, and retention opportunities.
    """
)

st.divider()

# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("🔎 Dashboard Filters")

# Risk filter
risk_options = ["All"] + sorted(df["RiskCategory"].dropna().unique().tolist())

selected_risk = st.sidebar.selectbox(
    "Risk Category",
    risk_options
)

# Persona filter
persona_options = ["All"] + sorted(df["PersonaName"].dropna().unique().tolist())

selected_persona = st.sidebar.selectbox(
    "Customer Persona",
    persona_options
)

# Apply filters

filtered_df = df.copy()

if selected_risk != "All":
    filtered_df = filtered_df[
        filtered_df["RiskCategory"] == selected_risk
    ]

if selected_persona != "All":
    filtered_df = filtered_df[
        filtered_df["PersonaName"] == selected_persona
    ]


# ============================================================
# 🎯 FILTERED CUSTOMER POPULATION
# ============================================================

st.subheader("🎯 Filtered Customer Population")

filter_col1, filter_col2, filter_col3 = st.columns(3)

with filter_col1:
    st.metric(
        "Selected Risk",
        selected_risk
    )

with filter_col2:
    st.metric(
        "Selected Persona",
        selected_persona
    )

with filter_col3:
    st.metric(
        "Matching Customers",
        f"{len(filtered_df):,}"
    )

# ============================================================
# BUSINESS ANALYTICS DASHBOARD
# ============================================================

st.header("📊 Business Analytics Dashboard")

st.write(
    "Executive overview of customer churn, risk, personas, "
    "and major business drivers."
)
# ============================================================
# FILTERED KPI SECTION
# ============================================================

total_customers = len(filtered_df)

avg_churn_probability = (
    filtered_df["ChurnProbability"].mean() * 100
    if len(filtered_df) > 0
    else 0
)

high_risk_customers = filtered_df[
    filtered_df["RiskCategory"].isin(["High", "Very High"])
].shape[0]

actual_churn_rate = (
    filtered_df["ActualChurn"].mean() * 100
    if len(filtered_df) > 0
    else 0
)



col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "👥 Customers",
        f"{total_customers:,}"
    )

with col2:
    st.metric(
        "📉 Actual Churn Rate",
        f"{actual_churn_rate:.2f}%"
    )

with col3:
    st.metric(
        "🤖 Avg Churn Probability",
        f"{avg_churn_probability:.2f}%"
    )

with col4:
    st.metric(
        "🚨 High Risk Customers",
        f"{high_risk_customers:,}"
    )


# ============================================================
# ROW 1
# RISK DISTRIBUTION + PERSONA DISTRIBUTION
# ============================================================

col1, col2 = st.columns(2)


# ------------------------------------------------------------
# Risk Distribution
# ------------------------------------------------------------

with col1:

    st.subheader("⚠️ Risk Distribution")

    risk_counts = (
        filtered_df["RiskCategory"]
        .value_counts()
        .reindex(
            ["Low", "Medium", "High", "Very High"],
            fill_value=0
        )
    )

    fig_risk = px.bar(
        x=risk_counts.index,
        y=risk_counts.values,
        labels={
            "x": "Risk Category",
            "y": "Customers"
        },
        title="Customer Risk Distribution"
    )

    fig_risk.update_layout(
        height=400,
        showlegend=False
    )

    st.plotly_chart(
        fig_risk,
        use_container_width=True
    )


# ------------------------------------------------------------
# Persona Distribution
# ------------------------------------------------------------

with col2:

    st.subheader("👥 Customer Persona Distribution")

    persona_counts = (
        filtered_df["PersonaName"]
        .value_counts()
    )

    fig_persona = px.bar(
        x=persona_counts.index,
        y=persona_counts.values,
        labels={
            "x": "Customer Persona",
            "y": "Customers"
        },
        title="Customer Persona Distribution"
    )

    fig_persona.update_layout(
        height=400,
        showlegend=False
    )

    st.plotly_chart(
        fig_persona,
        use_container_width=True
    )


# ============================================================
# ROW 2
# PERSONA CHURN + CONTRACT CHURN
# ============================================================

col3, col4 = st.columns(2)


# ------------------------------------------------------------
# Persona Churn
# ------------------------------------------------------------

with col3:

    st.subheader("📈 Persona Churn Analysis")

    persona_churn = (
        filtered_df
        .groupby("PersonaName")["ActualChurn"]
        .mean()
        .mul(100)
        .sort_values(ascending=False)
    )

    fig_persona_churn = px.bar(
        x=persona_churn.index,
        y=persona_churn.values,
        labels={
            "x": "Persona",
            "y": "Churn Rate (%)"
        },
        title="Actual Churn Rate by Persona"
    )

    fig_persona_churn.update_layout(
        height=400,
        showlegend=False
    )

    st.plotly_chart(
        fig_persona_churn,
        use_container_width=True
    )


# ------------------------------------------------------------
# Contract Churn
# ------------------------------------------------------------

with col4:

    st.subheader("📄 Contract Analysis")

    contract_churn = (
        filtered_df
        .groupby("Contract")["ActualChurn"]
        .mean()
        .mul(100)
        .sort_values(ascending=False)
    )

    fig_contract = px.bar(
        x=contract_churn.index,
        y=contract_churn.values,
        labels={
            "x": "Contract Type",
            "y": "Churn Rate (%)"
        },
        title="Actual Churn Rate by Contract"
    )

    fig_contract.update_layout(
        height=400,
        showlegend=False
    )

    st.plotly_chart(
        fig_contract,
        use_container_width=True
    )


# ============================================================
# ROW 3
# INTERNET SERVICE + PAYMENT METHOD
# ============================================================
col5, col6 = st.columns(2)

# ------------------------------------------------------------
# Internet Service
# ------------------------------------------------------------
with col5:

    st.subheader("🌐 Internet Service Analysis")

    internet_churn = (
        filtered_df
        .groupby("InternetService")["ActualChurn"]
        .mean()
        .mul(100)
        .sort_values(ascending=False)
    )

    fig_internet = px.bar(
        x=internet_churn.index,
        y=internet_churn.values,
        labels={
            "x": "Internet Service",
            "y": "Churn Rate (%)"
        },
        title="Actual Churn Rate by Internet Service"
    )

    fig_internet.update_xaxes(
        tickangle=0,
        automargin=True
    )

    fig_internet.update_layout(
        height=400,
        showlegend=False,
        margin=dict(
            l=60,
            r=20,
            t=60,
            b=110
        )
    )

    st.plotly_chart(
        fig_internet,
        use_container_width=True
    )


# ------------------------------------------------------------
# Payment Method
# ------------------------------------------------------------
with col6:

    st.subheader("💳 Payment Method Analysis")

    payment_churn = (
        filtered_df
        .groupby("PaymentMethod")["ActualChurn"]
        .mean()
        .mul(100)
        .sort_values(ascending=False)
    )

    fig_payment = px.bar(
        x=payment_churn.index,
        y=payment_churn.values,
        labels={
            "x": "Payment Method",
            "y": "Churn Rate (%)"
        },
        title="Actual Churn Rate by Payment Method"
    )

    fig_payment.update_xaxes(
        tickangle=0,
        automargin=True,
        tickfont=dict(size=10),
        ticktext=[
            "Electronic<br>check",
            "Mailed<br>check",
            "Bank transfer<br>(automatic)",
            "Credit card<br>(automatic)"
        ]
    )

    fig_payment.update_layout(
        height=400,
        showlegend=False,
        margin=dict(
            l=60,
            r=0,
            t=60,
            b=100
        )
    )

    st.plotly_chart(
        fig_payment,
        use_container_width=True
    )
# 
# ============================================================
# KEY BUSINESS INSIGHTS
# ============================================================

st.subheader("💡 Key Business Insights")


highest_persona = persona_churn.index[0]
highest_persona_rate = persona_churn.iloc[0]

highest_contract = contract_churn.index[0]
highest_contract_rate = contract_churn.iloc[0]

highest_payment = payment_churn.index[0]
highest_payment_rate = payment_churn.iloc[0]


st.info(
    f"""
### 🔎 Important Findings

**Highest-risk customer persona:**  
{highest_persona} — {highest_persona_rate:.2f}% actual churn

**Highest-churn contract type:**  
{highest_contract} — {highest_contract_rate:.2f}% actual churn

**Highest-churn payment method:**  
{highest_payment} — {highest_payment_rate:.2f}% actual churn

**High / Very High risk customers:**  
{high_risk_customers:,}

These insights can be used by the retention team to prioritize
customers and design targeted retention strategies.
"""
)


# ============================================================
# PERSONA SUMMARY TABLE
# ============================================================

st.subheader("📋 Customer Persona Summary")

persona_summary = (
    filtered_df.groupby("PersonaName")
    .agg(
        Customers=("PersonaName", "size"),
        AvgChurnProbability=("ChurnProbability", "mean"),
        ActualChurnRate=("ActualChurn", "mean")
    )
)

persona_summary["AvgChurnProbability"] *= 100
persona_summary["ActualChurnRate"] *= 100

persona_summary = persona_summary.round(2)

st.dataframe(
    persona_summary,
    use_container_width=True
)

# ============================================================
# HIGH-RISK CUSTOMERS
# ============================================================

st.divider()

st.subheader("⚠️ Highest-Risk Customers")

high_risk_df = (
    filtered_df.sort_values(
        "ChurnProbability",
        ascending=False
    )
    .head(10)
)

display_columns = [
    "tenure",
    "Contract",
    "InternetService",
    "TechSupport",
    "PaymentMethod",
    "MonthlyCharges",
    "PersonaName",
    "ChurnProbability",
    "RiskCategory",
    "Priority"
]

available_columns = [
    col for col in display_columns
    if col in high_risk_df.columns
]

st.dataframe(
    high_risk_df[available_columns],
    use_container_width=True
)

# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Telecom Churn Intelligence | XGBoost + Explainable AI + "
    "Customer Segmentation + Retention Analytics"
)
st.info(
    "The system combines predictive machine learning, "
    "behavioral segmentation, explainable AI, risk scoring, "
    "and personalized retention recommendations."
)
# --------------------------------------------------
# CUSTOMER RISK EXPLORER
# --------------------------------------------------

st.markdown("---")


# Customer selector
st.header("🔎 Customer Risk Explorer")

st.write(
    "Enter a Customer ID to view predicted churn risk "
    "and personalized retention recommendation."
)

customer_id = st.text_input(
    "Enter Customer ID",
    value="7590-VHVEG"
).strip()
if customer_id not in risk_data.index:
    st.error(f"Customer ID {customer_id} was not found.")
    st.stop()

customer = risk_data.loc[customer_id]

if customer_id not in risk_data.index:
    st.error(f"Customer ID {customer_id} was not found.")
    st.stop()

customer = risk_data.loc[customer_id]


# --------------------------------------------------
# CUSTOMER INFORMATION
# --------------------------------------------------

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Churn Probability",
        f"{customer['ChurnProbability'] * 100:.2f}%"
    )

with col2:
    st.metric(
        "Risk Category",
        customer["RiskCategory"]
    )

with col3:
    st.metric(
        "Priority",
        customer["Priority"]
    )

with col4:
    st.metric(
        "Persona",
        customer["PersonaName"]
    )

# --------------------------------------------------
# CUSTOMER DETAILS
# --------------------------------------------------

st.subheader("Customer Profile")

profile_col1, profile_col2 = st.columns(2)

with profile_col1:

    st.write(
        f"**Tenure:** {customer['tenure']} months"
    )

    st.write(
        f"**Contract:** {customer['Contract']}"
    )

    st.write(
        f"**Internet Service:** {customer['InternetService']}"
    )

    st.write(
        f"**Tech Support:** {customer['TechSupport']}"
    )

with profile_col2:

    st.write(
        f"**Payment Method:** {customer['PaymentMethod']}"
    )

    st.write(
        f"**Monthly Charges:** ${customer['MonthlyCharges']:.2f}"
    )

    st.write(
        f"**Total Charges:** ${customer['TotalCharges']:.2f}"
    )

    st.write(
        f"**Actual Churn:** "
        f"{'Yes' if customer['ActualChurn'] == 1 else 'No'}"
    )

# --------------------------------------------------
# RETENTION RECOMMENDATION
# --------------------------------------------------

st.subheader("🎯 Recommended Retention Action")

st.warning(
    customer["Recommendation"]
)
# ============================================================
# 🎯 RETENTION ACTION CENTER
# ============================================================

st.divider()

st.header("🎯 Retention Action Center")

st.write(
    "Identify existing customers who require retention intervention "
    "based on churn probability, customer value, and revenue exposure."
)

# ------------------------------------------------------------
# CREATE RETENTION DATA
# ------------------------------------------------------------

retention_df = risk_data.copy()

# Make sure required numeric columns are numeric
retention_df["ChurnProbability"] = pd.to_numeric(
    retention_df["ChurnProbability"],
    errors="coerce"
)

retention_df["MonthlyCharges"] = pd.to_numeric(
    retention_df["MonthlyCharges"],
    errors="coerce"
)

# ------------------------------------------------------------
# REVENUE AT RISK
# ------------------------------------------------------------

retention_df["RevenueAtRisk"] = (
    retention_df["MonthlyCharges"]
    * retention_df["ChurnProbability"]
)

# ------------------------------------------------------------
# RETENTION PRIORITY
# ------------------------------------------------------------

def determine_priority(row):

    churn_probability = row["ChurnProbability"]
    monthly_charges = row["MonthlyCharges"]

    # Very high churn + valuable customer
    if churn_probability >= 0.75 and monthly_charges >= 70:
        return "🔴 Critical"

    # High churn probability
    elif churn_probability >= 0.50:
        return "🟠 High Priority"

    # Moderate churn probability
    elif churn_probability >= 0.25:
        return "🟡 Medium"

    # Low churn probability
    else:
        return "🟢 Routine"


retention_df["RetentionPriority"] = retention_df.apply(
    determine_priority,
    axis=1
)

# ------------------------------------------------------------
# RETENTION ACTION
# ------------------------------------------------------------

def determine_action(row):

    priority = row["RetentionPriority"]

    contract = str(row.get("Contract", ""))
    tenure = row.get("tenure", 0)
    tech_support = str(row.get("TechSupport", ""))
    monthly_charges = row["MonthlyCharges"]
    payment_method = str(
        row.get("PaymentMethod", "")
    )

    actions = []

    # Main action based on risk
    if priority == "🔴 Critical":

        actions.append(
            "Immediate personalized retention outreach"
        )

    elif priority == "🟠 High Priority":

        actions.append(
            "Prioritize proactive retention contact"
        )

    elif priority == "🟡 Medium":

        actions.append(
            "Targeted engagement and close monitoring"
        )

    else:

        actions.append(
            "Continue normal loyalty engagement"
        )

    # Contract
    if contract == "Month-to-month":

        actions.append(
            "Offer longer-term contract incentive"
        )

    # Technical support
    if tech_support == "No":

        actions.append(
            "Offer proactive technical support"
        )

    # High-value customer
    if monthly_charges >= 80:

        actions.append(
            "Provide personalized high-value retention offer"
        )

    # Short tenure
    if tenure <= 12:

        actions.append(
            "Provide onboarding and early-stage engagement"
        )

    # Payment method
    if payment_method == "Electronic check":

        actions.append(
            "Encourage automatic payment options"
        )

    return " • ".join(actions)


retention_df["RecommendedAction"] = retention_df.apply(
    determine_action,
    axis=1
)

# ============================================================
# 📊 RETENTION PRIORITY OVERVIEW
# ============================================================

st.subheader("📊 Retention Priority Overview")

critical_count = (
    retention_df["RetentionPriority"]
    .eq("🔴 Critical")
    .sum()
)

high_count = (
    retention_df["RetentionPriority"]
    .eq("🟠 High Priority")
    .sum()
)

medium_count = (
    retention_df["RetentionPriority"]
    .eq("🟡 Medium")
    .sum()
)

routine_count = (
    retention_df["RetentionPriority"]
    .eq("🟢 Routine")
    .sum()
)

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "🔴 Critical",
        f"{critical_count:,}"
    )

with col2:

    st.metric(
        "🟠 High Priority",
        f"{high_count:,}"
    )

with col3:

    st.metric(
        "🟡 Medium",
        f"{medium_count:,}"
    )

with col4:

    st.metric(
        "🟢 Routine",
        f"{routine_count:,}"
    )

# ============================================================
# 💰 REVENUE EXPOSURE
# ============================================================

st.subheader("💰 Revenue Exposure")

critical_revenue = retention_df.loc[
    retention_df["RetentionPriority"] == "🔴 Critical",
    "RevenueAtRisk"
].sum()

high_revenue = retention_df.loc[
    retention_df["RetentionPriority"] == "🟠 High Priority",
    "RevenueAtRisk"
].sum()

total_revenue = retention_df[
    "RevenueAtRisk"
].sum()

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "Critical Revenue Exposure",
        f"{critical_revenue:,.2f}"
    )

with col2:

    st.metric(
        "High Priority Revenue Exposure",
        f"{high_revenue:,.2f}"
    )

with col3:

    st.metric(
        "Total Risk-Adjusted Revenue",
        f"{total_revenue:,.2f}"
    )

# ============================================================
# 🔎 CUSTOMER PRIORITY FILTER
# ============================================================

st.subheader("🔎 Customers Requiring Retention Action")

priority_options = [
    "All",
    "🔴 Critical",
    "🟠 High Priority",
    "🟡 Medium",
    "🟢 Routine"
]

selected_priority = st.selectbox(
    "Filter by Retention Priority",
    priority_options,
    key="retention_priority_filter"
)

priority_view = retention_df.copy()

if selected_priority != "All":

    priority_view = priority_view[
        priority_view["RetentionPriority"]
        == selected_priority
    ]

# Sort highest revenue exposure first
priority_view = priority_view.sort_values(
    "RevenueAtRisk",
    ascending=False
)

# ============================================================
# CUSTOMER TABLE
# ============================================================

display_columns = [
    "ChurnProbability",
    "RiskCategory",
    "Priority",
    "PersonaName",
    "MonthlyCharges",
    "RevenueAtRisk",
    "RetentionPriority",
    "RecommendedAction"
]

# Only use columns available in your dataset
display_columns = [
    column
    for column in display_columns
    if column in priority_view.columns
]

st.dataframe(
    priority_view[display_columns],
    use_container_width=True,
    hide_index=True
)

# ============================================================
# 🚨 TOP CUSTOMERS
# ============================================================

st.subheader("🚨 Top Customers Requiring Immediate Attention")

top_customers = retention_df.sort_values(
    "RevenueAtRisk",
    ascending=False
).head(10)

top_columns = [
    "ChurnProbability",
    "RiskCategory",
    "MonthlyCharges",
    "RevenueAtRisk",
    "RetentionPriority",
    "RecommendedAction"
]

top_columns = [
    column
    for column in top_columns
    if column in top_customers.columns
]

st.dataframe(
    top_customers[top_columns],
    use_container_width=True,
    hide_index=True
)
# --------------------------------------------------
# NEW CUSTOMER PREDICTION
# --------------------------------------------------

st.markdown("---")

st.header("🧠 New Customer Churn Prediction")

st.write(
    "Enter customer information to predict churn risk "
    "using the trained XGBoost model."
)

# Load trained model and preprocessor
xgb_model = joblib.load("xgb_model.pkl")
preprocessor = joblib.load("preprocessor.pkl")
with st.form("new_customer_form"):

    st.subheader("Customer Information")

    col1, col2, col3 = st.columns(3)

    with col1:

        gender = st.selectbox(
            "Gender",
            ["Female", "Male"]
        )

        senior_citizen = st.selectbox(
            "Senior Citizen",
            [0, 1]
        )

        partner = st.selectbox(
            "Partner",
            ["Yes", "No"]
        )

        dependents = st.selectbox(
            "Dependents",
            ["Yes", "No"]
        )

        tenure = st.number_input(
            "Tenure (months)",
            min_value=0,
            max_value=72,
            value=12
        )

    with col2:

        phone_service = st.selectbox(
            "Phone Service",
            ["Yes", "No"]
        )

        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["Yes", "No", "No phone service"]
        )

        internet_service = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        online_security = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"]
        )

        online_backup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"]
        )

        device_protection = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"]
        )

    with col3:

        tech_support = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"]
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"]
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"]
        )

        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

        paperless_billing = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"]
        )

        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

    monthly_charges = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        value=70.0
    )

    total_charges = st.number_input(
        "Total Charges",
        min_value=0.0,
        value=800.0
    )

    predict_button = st.form_submit_button(
        "🔮 Predict Churn Risk"
    )

 # --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if predict_button:

    # Create dataframe from user input
    new_customer = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }])

    # Transform input using saved preprocessor
    new_customer_transformed = preprocessor.transform(
        new_customer
    )

    # Predict churn probability
    churn_probability = xgb_model.predict_proba(
        new_customer_transformed
    )[0][1]

    # Display probability
    st.subheader("📊 Churn Prediction")

    st.metric(
        "Churn Probability",
        f"{churn_probability * 100:.2f}%"
    )
    # ============================================================
    # EXPLAINABLE AI
    # ============================================================

    st.divider()

    st.header("🧠 Explainable AI")

    st.write(
        "Understand which customer characteristics contributed "
        "most to the churn prediction."
    )

    st.subheader("🔍 Prediction Explanation")

    try:

        # Use the SAME customer that was used for prediction
        shap_input = new_customer_transformed

        # Create SHAP explainer
        explainer = shap.TreeExplainer(xgb_model)

        # Calculate SHAP values
        shap_values = explainer.shap_values(shap_input)

        # Handle SHAP output
        if isinstance(shap_values, list):
            shap_values = shap_values[1]

        shap_values = shap_values[0]

        # Get feature names from preprocessor
        feature_names = preprocessor.get_feature_names_out()

        # Create explanation dataframe
        explanation_df = pd.DataFrame({
            "Feature": feature_names,
            "SHAP Value": shap_values
        })

        # Calculate absolute impact
        explanation_df["Absolute Impact"] = (
            explanation_df["SHAP Value"].abs()
        )

        # Sort by strongest impact
        explanation_df = explanation_df.sort_values(
            "Absolute Impact",
            ascending=False
        )

        # Top 10 features
        top_features = explanation_df.head(10)

        st.write("### Top factors influencing this prediction")

        fig_shap = px.bar(
            top_features.sort_values("SHAP Value"),
            x="SHAP Value",
            y="Feature",
            orientation="h",
            title="Top 10 Churn Prediction Drivers"
        )

        fig_shap.update_layout(
            height=500
        )

        st.plotly_chart(
             fig_shap,
            use_container_width=True
        )

    except Exception as e:

        st.warning(
            "SHAP explanation could not be generated "
            "for this prediction."
        )

        st.caption(
            f"Technical details: {e}"
        )   
        # ============================================================
        # 🤖 DYNAMIC AI RETENTION RECOMMENDATION
        # ============================================================

    st.divider()

    st.header("🤖 AI Retention Recommendation")

# ------------------------------------------------------------
# Determine risk category
# ------------------------------------------------------------

    if churn_probability >= 0.75:

        risk_category = "Very High"
        priority = "Critical"

    elif churn_probability >= 0.50:

        risk_category = "High"
        priority = "High Priority"

    elif churn_probability >= 0.25:

        risk_category = "Medium"
        priority = "Monitor"

    else:

        risk_category = "Low"
        priority = "Routine"


# ------------------------------------------------------------
# Identify customer-specific risk factors
# ------------------------------------------------------------

    customer_factors = []

    if contract == "Month-to-month":

        customer_factors.append(
        "month-to-month contract"
        )

    if tenure <= 12:

        customer_factors.append(
        "short customer tenure"
    )

    if monthly_charges >= 80:

        customer_factors.append(
        "high monthly charges"
    )

    if tech_support == "No":

        customer_factors.append(
        "no technical support"
    )

    if online_security == "No":

        customer_factors.append(
        "no online security service"
    )

    if payment_method == "Electronic check":

        customer_factors.append(
        "electronic check payment method"
    )


# ------------------------------------------------------------
# Generate dynamic recommendation
# ------------------------------------------------------------

    if risk_category == "Very High":

        if customer_factors:

            factor_text = ", ".join(
            customer_factors[:3]
        )

            recommendation = (
                f"🚨 This customer has a very high churn risk "
                f"({churn_probability * 100:.2f}%). "
                f"Important risk factors include {factor_text}. "
                f"Immediate retention outreach is recommended. "
                f"Provide a personalized retention offer and "
                f"address the customer's major concerns."
        )

        else:

            recommendation = (
                f"🚨 This customer has a very high churn risk "
                f"({churn_probability * 100:.2f}%). "
                f"Immediate personalized retention outreach "
                f"is  recommended."
        )


    elif risk_category == "High":

        if customer_factors:

            factor_text = ", ".join(
                customer_factors[:3]
        )

            recommendation = (
                f"⚠️ This customer has a high churn risk "
                f"({churn_probability * 100:.2f}%). "
                f"Important risk factors include {factor_text}. "
                f"Prioritize retention outreach and address "
                f"these factors before churn occurs."
        )

        else:

            recommendation = (
                f"⚠️ This customer has a high churn risk "
                f"({churn_probability * 100:.2f}%). "
                f"Priority retention outreach is recommended."
        )


    elif risk_category == "Medium":

        if customer_factors:

            factor_text = ", ".join(
                customer_factors[:3]
        )

            recommendation = (
                f"🟡 This customer has a moderate churn risk "
                f"({churn_probability * 100:.2f}%). "
                f"Potential risk factors include {factor_text}. "
                f"Monitor the customer and use targeted "
                f"engagement to prevent churn risk from increasing."
        )

        else:

            recommendation = (
                f"🟡 This customer has a moderate churn risk "
                f"({churn_probability * 100:.2f}%). "
                f"Continue monitoring and targeted engagement."
        )


    else:

        if customer_factors:

            factor_text = ", ".join(
                customer_factors[:2]
        )

            recommendation = (
                f"🟢 This customer currently has a low churn risk "
                f"({churn_probability * 100:.2f}%). "
                f"Continue normal customer engagement. "
                f"However, monitor factors such as {factor_text} "
                f"to maintain customer loyalty."
        )

        else:

            recommendation = (
                f"🟢 This customer currently has a low churn risk "
                f"({churn_probability * 100:.2f}%). "
                f"Continue normal customer engagement and "
                f"loyalty activities."
        )


# ------------------------------------------------------------
# Display Risk and Priority
# ------------------------------------------------------------

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Risk Category",
            risk_category
    )

    with col2:

        st.metric(
            "Retention Priority",
            priority
    )


# ------------------------------------------------------------
# Display Dynamic Recommendation
# ------------------------------------------------------------

    st.subheader("🎯 AI-Generated Recommendation")

    if risk_category == "Very High":

        st.error(recommendation)

    elif risk_category == "High":

        st.warning(recommendation)

    elif risk_category == "Medium":

        st.info(recommendation)

    else:

        st.success(recommendation)

# ------------------------------------------------------------
# Customer Risk Analysis
# ------------------------------------------------------------

    if customer_factors:

        st.subheader("🔎 Customer Risk Analysis")

        risk_analysis = []

        if tenure <= 12:

            risk_analysis.append({
               "Risk Factor": "Short customer tenure",
                "Impact": "Moderate",
                "Business Action": "Strengthen onboarding and early customer engagement"
        })

        if contract == "Month-to-month":

            risk_analysis.append({
               "Risk Factor": "Month-to-month contract",
               "Impact": "High",
               "Business Action": "Consider offering a longer-term contract"
        })

        if monthly_charges >= 80:

            risk_analysis.append({
                "Risk Factor": "High monthly charges",
                "Impact": "Moderate",
                "Business Action": "Review pricing and provide personalized value"
        })

        if tech_support == "No":

            risk_analysis.append({
                "Risk Factor": "No technical support",
                "Impact": "Moderate",
                "Business Action": "Offer proactive technical support"
        })

        if online_security == "No":

            risk_analysis.append({
                "Risk Factor": "No online security",
                "Impact": "Low",
                "Business Action": "Consider offering security services"
        })

        if payment_method == "Electronic check":

            risk_analysis.append({
                "Risk Factor": "Electronic check payment",
                "Impact": "Low",
                "Business Action": "Encourage convenient automatic payment options"
        })

        if risk_analysis:

            risk_df = pd.DataFrame(risk_analysis)

            st.dataframe(
                risk_df,
                use_container_width=True,
                hide_index=True
        )# ============================================================
# 💰 REVENUE / BUSINESS IMPACT ANALYSIS
# ============================================================

    st.divider()

    st.header("💰 Revenue & Business Impact Analysis")

    st.write(
        "Estimate the customer's potential monthly revenue exposure "
        "based on their predicted churn probability."
)

# ------------------------------------------------------------
# Calculate revenue exposure
# ------------------------------------------------------------

    monthly_revenue = monthly_charges

    revenue_at_risk = (
        monthly_revenue * churn_probability
)

    annual_revenue_at_risk = (
        revenue_at_risk * 12
)

# ------------------------------------------------------------
# Display financial metrics
# ------------------------------------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Monthly Customer Value",
            f"{monthly_revenue:,.2f}"
    )

    with col2:

        st.metric(
            "Monthly Revenue at Risk",
            f"{revenue_at_risk:,.2f}"
    )

    with col3:

        st.metric(
            "Annual Revenue Exposure",
            f"{annual_revenue_at_risk:,.2f}"
    )

# ------------------------------------------------------------
# Business impact interpretation
# ------------------------------------------------------------

    st.subheader("📊 Business Impact")

    if churn_probability >= 0.75:

        st.error(
            f"🚨 Critical business risk: approximately "
            f"{revenue_at_risk:,.2f} per month is exposed "
            f"to potential churn."
    )

    elif churn_probability >= 0.50:

        st.warning(
            f"⚠️ High business risk: approximately "
            f"{revenue_at_risk:,.2f} per month is exposed "
            f"to potential churn."
    )

    elif churn_probability >= 0.25:

        st.info(
            f"🟡 Moderate business risk: approximately "
            f"{revenue_at_risk:,.2f} per month is exposed "
            f"to potential churn."
    )

    else:

        st.success(
            f"🟢 Low business risk: approximately "
            f"{revenue_at_risk:,.2f} per month is "
            f"risk-adjusted revenue exposure."
    )

# ------------------------------------------------------------
# Revenue interpretation
# ------------------------------------------------------------

    st.subheader("💡 Revenue Interpretation")

    st.write(
        f"The customer currently generates approximately "
        f"{monthly_revenue:,.2f} in monthly charges. "
        f"Based on the predicted churn probability of "
        f"{churn_probability * 100:.2f}%, the estimated "
        f"risk-adjusted monthly revenue exposure is "
        f"{revenue_at_risk:,.2f}."
)
# ============================================================
# 📈 MODEL PERFORMANCE & VALIDATION
# ============================================================

st.divider()

st.header("📈 Model Performance & Validation")

st.write(
    "Performance of the trained XGBoost churn prediction model "
    "on the evaluation dataset."
)

# ------------------------------------------------------------
# MODEL METRICS
# ------------------------------------------------------------

col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.metric(
        "Accuracy",
        "79.67%"
    )

with col2:
    st.metric(
        "Precision",
        "64.01%"
    )

with col3:
    st.metric(
        "Recall",
        "53.74%"
    )

with col4:
    st.metric(
        "F1 Score",
        "58.43%"
    )

with col5:
    st.metric(
        "ROC-AUC",
        "0.8341"
    )

# ------------------------------------------------------------
# MODEL INTERPRETATION
# ------------------------------------------------------------

st.subheader("🔍 Model Interpretation")

st.info(
    "The XGBoost model demonstrates good overall discrimination "
    "between customers who are likely to churn and customers "
    "who are likely to stay, with a ROC-AUC of 0.8341."
)

st.write(
    "Precision indicates how many customers predicted as churn "
    "were actually churners, while recall indicates how many "
    "actual churners were successfully identified by the model."
)

# ------------------------------------------------------------
# BUSINESS INTERPRETATION
# ------------------------------------------------------------

st.subheader("💼 Business Interpretation")

st.write(
    "The model can be used as a decision-support system to "
    "identify customers who may require proactive retention "
    "intervention. The predictions should be combined with "
    "customer value, risk factors, and business rules before "
    "taking retention action."
)
