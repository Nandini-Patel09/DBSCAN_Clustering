import pandas as pd
import pickle
import os

from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

# Load Dataset
df = pd.read_csv("data/Wholesale customers data.csv")

# Remove categorical columns
X = df.drop(columns=["Channel", "Region"])

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train DBSCAN
model = DBSCAN(
    eps=1.5,
    min_samples=5
)

model.fit(X_scaled)

# Save model and scaler
os.makedirs("models", exist_ok=True)

with open("models/dbscan_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("models/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("DBSCAN Model Saved Successfully!")