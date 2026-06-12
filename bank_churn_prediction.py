# =====================================================
# BANK CUSTOMER CHURN PREDICTION PROJECT
# =====================================================

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

import pickle

# =====================================================
# LOAD DATASET
# =====================================================

df = pd.read_csv("Bank_Churn.csv")

print("Dataset Shape:")
print(df.shape)

print("\nFirst 5 Rows:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

# =====================================================
# DROP UNNECESSARY COLUMNS
# =====================================================

drop_cols = ["CustomerId", "Surname"]

for col in drop_cols:
    if col in df.columns:
        df.drop(col, axis=1, inplace=True)

# =====================================================
# FEATURE ENGINEERING
# =====================================================

df["BalanceSalaryRatio"] = (
    df["Balance"] /
    (df["EstimatedSalary"] + 1)
)

df["ProductDensity"] = (
    df["NumOfProducts"] /
    (df["Tenure"] + 1)
)

df["EngagementProduct"] = (
    df["IsActiveMember"] *
    df["NumOfProducts"]
)

df["AgeTenure"] = (
    df["Age"] *
    df["Tenure"]
)

# =====================================================
# EDA VISUALIZATIONS
# =====================================================

plt.figure(figsize=(6,4))
sns.countplot(x="Exited", data=df)
plt.title("Customer Churn Distribution")
plt.show()

plt.figure(figsize=(6,4))
sns.boxplot(x="Exited", y="Age", data=df)
plt.title("Age vs Churn")
plt.show()

if "Geography" in df.columns:
    plt.figure(figsize=(6,4))
    sns.countplot(x="Geography", hue="Exited", data=df)
    plt.title("Geography vs Churn")
    plt.show()

# =====================================================
# ENCODE CATEGORICAL VARIABLES
# =====================================================

df = pd.get_dummies(
    df,
    columns=["Geography", "Gender"],
    drop_first=True
)

# =====================================================
# CORRELATION HEATMAP
# =====================================================

plt.figure(figsize=(12,8))
sns.heatmap(
    df.corr(),
    cmap="coolwarm"
)
plt.title("Correlation Heatmap")
plt.show()

# =====================================================
# DEFINE FEATURES & TARGET
# =====================================================

X = df.drop("Exited", axis=1)

y = df["Exited"]

# =====================================================
# TRAIN TEST SPLIT
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20