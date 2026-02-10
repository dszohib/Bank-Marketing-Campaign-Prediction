import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Bank Marketing Prediction", layout="wide")

st.title("🏦 Bank Marketing Campaign Prediction Dashboard")
st.write("Predict whether a customer will subscribe to a term deposit.")

model = joblib.load("models/bank_marketing_model.pkl")

st.sidebar.header("Customer Details Input")

age = st.sidebar.number_input("Age", min_value=18, max_value=100, value=30)
job = st.sidebar.selectbox("Job", ["admin.", "blue-collar", "entrepreneur", "housemaid", "management",
                                  "retired", "self-employed", "services", "student", "technician",
                                  "unemployed", "unknown"])
marital = st.sidebar.selectbox("Marital Status", ["married", "single", "divorced", "unknown"])
education = st.sidebar.selectbox("Education", ["basic.4y", "basic.6y", "basic.9y", "high.school",
                                              "illiterate", "professional.course", "university.degree",
                                              "unknown"])
default = st.sidebar.selectbox("Has Credit Default?", ["yes", "no", "unknown"])
housing = st.sidebar.selectbox("Has Housing Loan?", ["yes", "no", "unknown"])
loan = st.sidebar.selectbox("Has Personal Loan?", ["yes", "no", "unknown"])
contact = st.sidebar.selectbox("Contact Type", ["cellular", "telephone"])
month = st.sidebar.selectbox("Month", ["jan", "feb", "mar", "apr", "may", "jun",
                                       "jul", "aug", "sep", "oct", "nov", "dec"])
day_of_week = st.sidebar.selectbox("Day of Week", ["mon", "tue", "wed", "thu", "fri"])
duration = st.sidebar.number_input("Call Duration (seconds)", min_value=0, max_value=5000, value=200)
campaign = st.sidebar.number_input("Campaign Contacts", min_value=1, max_value=50, value=2)
pdays = st.sidebar.number_input("Days since last contact (pdays)", min_value=-1, max_value=999, value=999)
previous = st.sidebar.number_input("Previous Contacts", min_value=0, max_value=50, value=0)
poutcome = st.sidebar.selectbox("Previous Outcome", ["failure", "nonexistent", "success"])

emp_var_rate = st.sidebar.number_input("Employment Variation Rate", value=1.1)
cons_price_idx = st.sidebar.number_input("Consumer Price Index", value=93.2)
cons_conf_idx = st.sidebar.number_input("Consumer Confidence Index", value=-40.0)
euribor3m = st.sidebar.number_input("Euribor 3 Month Rate", value=4.8)
nr_employed = st.sidebar.number_input("Number of Employees", value=5191.0)

input_data = pd.DataFrame([{
    "age": age,
    "job": job,
    "marital": marital,
    "education": education,
    "default": default,
    "housing": housing,
    "loan": loan,
    "contact": contact,
    "month": month,
    "day_of_week": day_of_week,
    "duration": duration,
    "campaign": campaign,
    "pdays": pdays,
    "previous": previous,
    "poutcome": poutcome,
    "emp.var.rate": emp_var_rate,
    "cons.price.idx": cons_price_idx,
    "cons.conf.idx": cons_conf_idx,
    "euribor3m": euribor3m,
    "nr.employed": nr_employed
}])

prediction = model.predict(input_data)[0]
probability = model.predict_proba(input_data)[0][1]

st.subheader("📌 Prediction Result")

if prediction == 1:
    st.success(f"✅ Customer WILL subscribe (Probability: {probability:.2f})")
else:
    st.error(f"❌ Customer will NOT subscribe (Probability: {probability:.2f})")

st.markdown("---")
st.subheader("📂 Sample Dataset Preview")

try:
    df = pd.read_csv("data/processed/cleaned_bank_data.csv")
    st.dataframe(df.head(20))
except:
    st.warning("Dataset not found. Please run preprocessing first.")
