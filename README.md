# Student Performance Predictor AI

## Project description
A beginner-friendly AI/ML project that predicts a student's expected performance score (0–100) using simple inputs: study hours, attendance, previous marks, assignment score, and sleep hours. The app also provides a performance category and personalized recommendations.

## Problem statement
Students and mentors want a quick, interpretable tool to estimate expected performance and get actionable tips to improve.

## Features
- Predict expected score (0–100)
- Performance category: Poor / Average / Good / Excellent
- Personalized recommendations
- Simple Streamlit web UI for interactive use

## Technologies used
- Python
- Pandas, NumPy
- Scikit-learn (Linear Regression)
- Streamlit (web UI)
- Joblib (model save/load)
- Git / GitHub

## Machine learning algorithm
**Linear Regression** — a simple, interpretable regression algorithm suitable for predicting a continuous score from numeric features. It is fast to train and easy to explain to beginners.

## Dataset
A synthetic dataset (`dataset/student_data.csv`) with 800 samples and columns:
- `study_hours`, `attendance`, `previous_marks`, `assignment_score`, `sleep_hours`, `performance_score`

## How the system works
1. Load dataset and preprocess (handle missing values).
2. Split into train/test sets.
3. Scale features using `StandardScaler`.
4. Train `LinearRegression`.
5. Save model and scaler.
6. Streamlit app loads model and scaler, accepts user inputs, scales them, predicts score, and shows recommendations.

## Project structure
