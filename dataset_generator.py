# dataset_generator.py
import numpy as np
import pandas as pd

np.random.seed(42)

n = 800  # number of samples

# Generate features with realistic ranges and correlations
study_hours = np.clip(np.random.normal(loc=4.5, scale=2.0, size=n), 0, 12)  # hours/day
attendance = np.clip(np.random.normal(loc=82, scale=10, size=n), 40, 100)   # percent
previous_marks = np.clip(np.random.normal(loc=65, scale=15, size=n), 0, 100) # percent
assignment_score = np.clip(np.random.normal(loc=70, scale=18, size=n), 0, 100) # percent
sleep_hours = np.clip(np.random.normal(loc=7, scale=1.2, size=n), 4, 10)    # hours/day

# Create a target (performance_score) as a weighted combination + noise
# Weights chosen to reflect reasonable influence
performance_score = (
    3.5 * study_hours +        # each hour helps
    0.25 * attendance +        # attendance matters moderately
    0.35 * previous_marks +    # previous marks are strong indicator
    0.3 * assignment_score +   # assignment performance matters
    1.5 * sleep_hours          # healthy sleep helps
)

# Normalize and add noise
performance_score = performance_score / performance_score.max() * 100
performance_score = performance_score + np.random.normal(loc=0, scale=5, size=n)
performance_score = np.clip(performance_score, 0, 100)

df = pd.DataFrame({
    "study_hours": np.round(study_hours, 2),
    "attendance": np.round(attendance, 1),
    "previous_marks": np.round(previous_marks, 1),
    "assignment_score": np.round(assignment_score, 1),
    "sleep_hours": np.round(sleep_hours, 2),
    "performance_score": np.round(performance_score, 1)
})

# Save to CSV
df.to_csv("dataset/student_data.csv", index=False)
print("Saved dataset/student_data.csv with", len(df), "rows")
