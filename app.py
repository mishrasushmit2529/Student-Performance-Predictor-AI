# app.py
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import os

# Paths
MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
COLUMNS_PATH = os.path.join(MODEL_DIR, "columns.pkl")

st.set_page_config(page_title="Student Performance Predictor AI", layout="centered")

# Simple CSS to make app look nicer
st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(180deg,#f8fafc,#ffffff); }
    .big-title { font-size:28px; font-weight:700; }
    .subtitle { color: #6b7280; margin-bottom: 20px; }
    .card { padding: 16px; border-radius: 8px; background: #ffffff; box-shadow: 0 1px 3px rgba(0,0,0,0.06); }
    </style>
    """,
    unsafe_allow_html=True,
)

# Header
st.markdown('<div class="big-title">🎓 Student Performance Predictor AI</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Predict • Analyze • Improve</div>', unsafe_allow_html=True)
st.write("---")

# Load model artifacts
if not (os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH) and os.path.exists(COLUMNS_PATH)):
    st.error("Model files not found. Please run train.py first to generate model files.")
    st.stop()

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
feature_cols = joblib.load(COLUMNS_PATH)

# Input UI
with st.container():
    st.markdown("### Enter student details")
    col1, col2 = st.columns(2)
    with col1:
        study_hours = st.number_input("Study Hours per day", min_value=0.0, max_value=24.0, value=4.0, step=0.5)
        attendance = st.slider("Attendance (%)", min_value=0, max_value=100, value=80)
        previous_marks = st.slider("Previous Marks (%)", min_value=0, max_value=100, value=65)
    with col2:
        assignment_score = st.slider("Assignment Score (%)", min_value=0, max_value=100, value=70)
        sleep_hours = st.number_input("Sleep Hours per day", min_value=0.0, max_value=24.0, value=7.0, step=0.5)
        st.write("")  # spacing

    st.write("---")
    predict_button = st.button("🔮 Predict Performance")

# Prediction logic
def categorize(score):
    if score < 50:
        return "Poor"
    elif score < 65:
        return "Average"
    elif score < 80:
        return "Good"
    else:
        return "Excellent"

def recommendations(inputs, score):
    recs = []
    if inputs["study_hours"] < 3.5:
        recs.append("📚 Increase study hours to at least 3–4 hours daily.")
    else:
        recs.append("📚 Keep your study routine consistent.")

    if inputs["attendance"] < 85:
        recs.append("🏫 Try to maintain attendance above 85% for better understanding.")
    else:
        recs.append("🏫 Good attendance — keep it up.")

    if inputs["assignment_score"] < 70:
        recs.append("📝 Focus on assignments; they boost continuous assessment.")
    else:
        recs.append("📝 Assignment performance is good.")

    if inputs["previous_marks"] < 60:
        recs.append("🔁 Review past topics and clear fundamentals.")
    else:
        recs.append("🔁 Build on your strengths from previous marks.")

    if inputs["sleep_hours"] < 6.5:
        recs.append("😴 Aim for 6.5–8 hours of sleep for better concentration.")
    else:
        recs.append("😴 Good sleep habits — maintain them.")

    # Add a short tip based on predicted score
    if score < 50:
        recs.append("🔔 Consider a study plan and ask teachers for help.")
    elif score < 65:
        recs.append("🔔 Small improvements in study and assignments can raise your score.")
    else:
        recs.append("🔔 Keep practicing and take mock tests to improve further.")

    return recs

if predict_button:
    # Prepare input
    input_df = pd.DataFrame([[
        float(study_hours),
        float(attendance),
        float(previous_marks),
        float(assignment_score),
        float(sleep_hours)
    ]], columns=feature_cols)

    # Scale and predict
    X_scaled = scaler.transform(input_df.values)
    pred = model.predict(X_scaled)[0]
    pred = float(np.round(pred, 1))
    pred = max(0.0, min(100.0, pred))  # clamp to 0-100

    category = categorize(pred)
    recs = recommendations(input_df.iloc[0].to_dict(), pred)

    # Display results
    st.markdown("### Prediction Result")
    c1, c2, c3 = st.columns([1,1,1])
    c1.metric("Predicted Score", f"{pred} %")
    c2.metric("Performance Category", category)
    # Show progress bar visually
    c3.progress(int(pred))

    st.write("---")
    st.markdown("#### Personalized Recommendations")
    for r in recs:
        st.write(r)

    st.write("---")
    st.info("Note: This is a simple predictive demo using Linear Regression. Use recommendations as guidance, not absolute truth.")
