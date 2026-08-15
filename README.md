# 📊 Telecom Churn Intelligence

## AI-Powered Customer Churn Prediction and Retention System

Telecom Churn Intelligence is an end-to-end machine learning and business intelligence application that predicts customer churn, identifies high-risk customers, creates customer personas, provides explainable AI insights, recommends retention actions, and estimates business revenue exposure.

This project combines predictive analytics, customer segmentation, explainable AI, and interactive dashboards to support customer retention strategies.

---

## 🚀 Live Demo

Streamlit Application:

https://telecom-churn-intelligence-5qnkuukrqsyghhsipqbtgd.streamlit.app/


## 🎯 Project Objectives

- Predict customer churn probability using Machine Learning
- Identify high-risk customers
- Segment customers into business personas
- Explain predictions using SHAP Explainable AI
- Generate personalized retention recommendations
- Estimate revenue at risk
- Support business decision-making through interactive dashboards

---

## 🛠 Technologies Used

### Programming Language
- Python

### Machine Learning
- Scikit-Learn
- XGBoost
- K-Means Clustering

### Explainable AI
- SHAP

### Visualization
- Plotly

### Dashboard
- Streamlit

### Data Processing
- Pandas
- NumPy

---

## 📂 Dataset

Dataset: Telco Customer Churn Dataset

Features include:

- Customer demographics
- Contract type
- Internet service
- Payment method
- Monthly charges
- Total charges
- Technical support
- Online services
- Customer tenure

---

## 🤖 Machine Learning Pipeline

```text
Raw Data
    ↓
Data Cleaning
    ↓
Feature Engineering
    ↓
Preprocessing
    ↓
XGBoost Churn Prediction
    ↓
K-Means Customer Segmentation
    ↓
Risk Scoring
    ↓
SHAP Explainability
    ↓
Retention Recommendation
    ↓
Business Dashboard
```

---

## 👥 Customer Personas

The system segments customers into four personas:

- New Low-Spend
- Long-Term High-Value
- Loyal Low-Spend
- New High-Spend

---

## 📈 Model Performance

| Metric | Value |
|----------|---------|
| Accuracy | 79.67% |
| Precision | 64.01% |
| Recall | 53.74% |
| F1 Score | 58.43% |
| ROC-AUC | 0.8341 |

---

## 📊 Dashboard Features

### Business Analytics Dashboard

- Customer KPIs
- Risk Distribution
- Persona Analysis
- Contract Analysis
- Payment Method Analysis
- Revenue Exposure

### Customer Risk Explorer

- Search customer by ID
- View churn probability
- View risk category
- View recommendations

### Retention Action Center

- Retention priorities
- Revenue at risk
- Customer actions

### New Customer Prediction

- Predict churn for new customers

### Explainable AI

- SHAP feature importance
- Prediction drivers

### Revenue & Business Impact

- Revenue exposure
- Annual risk estimation

---

## 💡 Business Impact

This system helps businesses:

- Reduce customer churn
- Prioritize retention efforts
- Improve customer satisfaction
- Protect revenue
- Support data-driven decisions

---

## 📁 Project Structure

```text
telecom-churn-intelligence/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── customer_business_intelligence.csv
├── customer_risk_intelligence.csv
│
├── xgb_model.pkl
├── preprocessor.pkl
├── kmeans_model.pkl
├── persona_names.pkl
└── feature_names.pkl
```

---

## ▶️ Run Locally

Install requirements:

```bash
pip install -r requirements.txt
```

Run Streamlit:

```bash
streamlit run app.py
```

---

## 🔮 Future Enhancements

- LLM-powered customer recommendations
- Real-time churn monitoring
- Automated email retention campaigns
- Multi-agent AI analytics
- Cloud database integration

---

## 👨‍💻 Author

Gangaprithi

Project developed for:

IBM Internship / Telecom Customer Churn Intelligence Project

---

## 📜 License

This project is for educational and research purposes.