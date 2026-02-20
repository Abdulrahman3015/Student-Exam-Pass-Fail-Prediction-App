# app.py
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# -------------------------------
# Load dataset safely
# -------------------------------
@st.cache_data
def load_data():
    try:
        # Kaggle student dataset uses ';' as separator
        df = pd.read_csv("student-mat.csv", sep=";")

        # Safety fallback if separator was wrong
        if df.shape[1] == 1:
            df = pd.read_csv("student-mat.csv", sep=",")
    except FileNotFoundError:
        st.error("❌ student-mat.csv not found. Place it in the same folder as app.py")
        st.stop()

    return df

# -------------------------------
# Streamlit UI
# -------------------------------
st.set_page_config(page_title="Student Pass Prediction", layout="centered")
st.title("🎓 Student Exam Pass Prediction")
st.write("Predict whether a student will **PASS or FAIL** the final exam")

# Load data
df = load_data()

# Show dataset preview
st.subheader("📊 Dataset Preview")
st.dataframe(df.head())

# Confirm columns
st.subheader("🔎 Columns Detected")
st.write(df.columns.tolist())

# -------------------------------
# Feature selection
# -------------------------------
features = ['studytime', 'absences', 'G1', 'G2']
target = 'G3'

# Validate columns
missing = [col for col in features + [target] if col not in df.columns]
if missing:
    st.error(f"❌ Missing columns in dataset: {missing}")
    st.stop()

X = df[features]
y = (df[target] >= 10).astype(int)  # Pass = 1, Fail = 0

# -------------------------------
# Train model
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

st.subheader("📈 Model Performance")
st.write(f"**Accuracy:** {accuracy_score(y_test, y_pred):.2f}")
st.text("Classification Report:")
st.text(classification_report(y_test, y_pred))

# -------------------------------
# User input section
# -------------------------------
st.subheader("🧑‍🎓 Predict for a New Student")

studytime = st.slider("Study Time (1 = low, 4 = high)", 1, 4, 2)
absences = st.slider("Number of Absences", 0, 100, 5)
g1 = st.slider("First Period Grade (G1)", 0, 20, 10)
g2 = st.slider("Second Period Grade (G2)", 0, 20, 10)

if st.button("Predict Result"):
    input_data = np.array([[studytime, absences, g1, g2]])
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    if prediction == 1:
        st.success(f"✅ PASS (Probability: {probability:.2f})")
    else:
        st.error(f"❌ FAIL (Probability: {probability:.2f})")

st.caption("📌 Logistic Regression | Kaggle Student Dataset | Streamlit App")