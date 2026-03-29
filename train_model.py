import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import pickle

# Load dataset
df = pd.read_csv("career_compass_dataset.csv")

# Initialize encoders
encoders = {}
categorical_cols = ["programming_skills", "areas_of_interest", "hobbies"]

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

# Features and target
X = df[["programming_skills", "areas_of_interest", "academic_percentage", "hobbies"]]
y = df["career"]

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# Save model and encoders
with open("model.pkl", "wb") as f:
    pickle.dump({"model": model, "encoders": encoders}, f)

print("Model trained and saved as model.pkl")
