import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Project Base Directory
BASE_DIR = Path(__file__).resolve().parent.parent

# File Paths
DATA_PATH = BASE_DIR / "data" / "cleaned_ev_charging_data.csv"
MODEL_PATH = BASE_DIR / "models" / "ev_demand_model.pkl"

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

# Convert datetime
df["StartDatetime"] = pd.to_datetime(df["StartDatetime"])

# Create time features
df["Hour"] = df["StartDatetime"].dt.hour
df["DayOfWeek"] = df["StartDatetime"].dt.dayofweek
df["Month"] = df["StartDatetime"].dt.month

# Input features
features = [
    "ChargerCompany",
    "Location",
    "ChargerType",
    "Duration",
    "Hour",
    "DayOfWeek",
    "Month"
]

X = df[features]
y = df["Demand"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Loading trained model...")

model = joblib.load(MODEL_PATH)

print("Evaluating model...")

predictions = model.predict(X_test)

# Evaluation Metrics
mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = mse ** 0.5
r2 = r2_score(y_test, predictions)

print("\n========== MODEL EVALUATION ==========")
print(f"MAE      : {mae:.4f}")
print(f"MSE      : {mse:.4f}")
print(f"RMSE     : {rmse:.4f}")
print(f"R2 Score : {r2:.4f}")
print("======================================")

print("\nModel Evaluation Completed Successfully!")