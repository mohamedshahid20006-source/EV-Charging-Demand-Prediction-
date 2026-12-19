import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("data/cleaned_ev_charging_data.csv")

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

# Categorical features
categorical_features = [
    "ChargerCompany",
    "Location",
    "ChargerType"
]

# Numerical features
numerical_features = [
    "Duration",
    "Hour",
    "DayOfWeek",
    "Month"
]

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         categorical_features)
    ],
    remainder="passthrough"
)

# Model
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", ExtraTreesRegressor(
        n_estimators=150,
        random_state=42,
        n_jobs=-1,
        min_samples_leaf=2
    ))
])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Train
print("Training Improved EV Demand Model...")

model.fit(X_train, y_train)

# Prediction
predictions = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, predictions)
rmse = mean_squared_error(y_test, predictions) ** 0.5
r2 = r2_score(y_test, predictions)

print("\nImproved Model Training Completed!")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 4))

# Save model
joblib.dump(model, "models/ev_demand_model.pkl")

print("\nModel Saved Successfully!")