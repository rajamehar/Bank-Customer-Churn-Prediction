import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Bank Customer Churn Prediction")

st.title("🏦 Bank Customer Churn Prediction")
st.write("Predict whether a bank customer is likely to churn.")

# Load dataset
df = pd.read_csv("dataset.csv")

# Drop unnecessary columns
drop_cols = ["CustomerId", "Surname"]
for col in drop_cols:
    if col in df.columns:
        df.drop(col, axis=1, inplace=True)

# Convert categorical columns
df = pd.get_dummies(df, columns=["Geography", "Gender"], drop_first=True)

# Features and target
X = df.drop("Exited", axis=1)
y = df["Exited"]

# Train model
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

st.subheader("Enter Customer Details")

credit_score = st.number_input("Credit Score", 300, 900, 650)
age = st.number_input("Age", 18, 100, 35)
tenure = st.number_input("Tenure", 0, 10, 5)
balance = st.number_input("Balance", 0.0, 300000.0, 50000.0)
num_products = st.number_input("Number of Products", 1, 4, 1)
has_card = st.selectbox("Has Credit Card", [0, 1])
active_member = st.selectbox("Is Active Member", [0, 1])
salary = st.number_input("Estimated Salary", 0.0, 300000.0, 50000.0)

if st.button("Predict Churn"):

    input_data = pd.DataFrame(
        [[
            2025,
            credit_score,
            age,
            tenure,
            balance,
            num_products,
            has_card,
            active_member,
            salary
        ]],
        columns=[
            "Year",
            "CreditScore",
            "Age",
            "Tenure",
            "Balance",
            "NumOfProducts",
            "HasCrCard",
            "IsActiveMember",
            "EstimatedSalary"
        ]
    )

    # Add missing columns
    for col in X.columns:
        if col not in input_data.columns:
            input_data[col] = 0

    input_data = input_data[X.columns]

    prediction = model.predict(input_data)[0]

    if prediction == 1:
        st.error("⚠️ Customer is likely to churn.")
    else:
        st.success("✅ Customer is likely to stay.")