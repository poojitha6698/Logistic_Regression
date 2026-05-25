import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

st.set_page_config(page_title="Bank Deposit Prediction", layout="wide")

st.title("Bank Deposit Prediction using Logistic Regression")

# =========================
# LOAD DATASET
# =========================

df = pd.read_csv('data/bank.csv')

st.subheader("Dataset Preview")
st.dataframe(df.head())

# =========================
# DATA PREPROCESSING
# =========================

st.subheader("Dataset Information")
st.write(df.shape)
st.write(df.dtypes)

st.subheader("Missing Values")
st.write(df.isnull().sum())

# Encode categorical columns
le_dict = {}

for col in df.select_dtypes(include='object').columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    le_dict[col] = le

# =========================
# EDA SECTION
# =========================

from src.eda import show_eda

show_eda(df)

# =========================
# FEATURE ENGINEERING
# =========================

st.header("Feature Engineering")

X = df.drop('deposit', axis=1)
y = df['deposit']

st.write("Features Shape:", X.shape)
st.write("Target Shape:", y.shape)

# =========================
# TRAIN TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

st.write("Training Data Shape:", X_train.shape)
st.write("Testing Data Shape:", X_test.shape)

# =========================
# MODEL TRAINING
# =========================

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

st.success("Model Training Completed")

# =========================
# PREDICTIONS
# =========================

y_pred = model.predict(X_test)

# =========================
# EVALUATION METRICS
# =========================

st.header("Model Evaluation")

accuracy = accuracy_score(y_test, y_pred)
st.write(f"Accuracy Score: {accuracy:.2f}")

# Confusion Matrix
st.subheader("Confusion Matrix")
fig6, ax6 = plt.subplots()
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues', ax=ax6)
st.pyplot(fig6)

# Classification Report
st.subheader("Classification Report")
st.text(classification_report(y_test, y_pred))

# =========================
# SAVE MODEL
# =========================

joblib.dump(model, 'models/logistic_model.pkl')

st.success("Model Saved Successfully")

# =========================
# USER PREDICTION SECTION
# =========================

st.header("Predict New Data")

age = st.slider('Age', 18, 95, 30)
balance = st.number_input('Balance', value=1000)
duration = st.number_input('Duration', value=100)
campaign = st.number_input('Campaign', value=1)
pdays = st.number_input('Pdays', value=-1)
previous = st.number_input('Previous', value=0)

input_data = np.array([[age, 0, 1, 1, 0, balance, 1, 0, 0, 5, 8, duration, campaign, pdays, previous, 0]])

if st.button("Predict"):
    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.success("Customer Will Subscribe Deposit")
    else:
        st.error("Customer Will Not Subscribe Deposit")

