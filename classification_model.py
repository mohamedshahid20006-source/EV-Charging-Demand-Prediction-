import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

# Load dataset
print("Loading dataset...")

df = pd.read_csv("data/cleaned_ev_charging_data.csv")

# Convert datetime
df["StartDatetime"] = pd.to_datetime(df["StartDatetime"])

# Create time features
df["Hour"] = df["StartDatetime"].dt.hour
df["DayOfWeek"] = df["StartDatetime"].dt.day_of_week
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

# Create classification target
median_demand = df["Demand"].median()

y = (df["Demand"] >= median_demand).astype(int)

print("Demand Threshold:", median_demand)
print("Class Distribution:")
print(y.value_counts())

# Categorical features
categorical_features = [
    "ChargerCompany",
    "Location",
    "ChargerType"
]

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ],
    remainder="passthrough"
)

# Classification model
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=150,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced"
    ))
])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train model
print("\nTraining EV Demand Classification Model...")

model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

# Evaluation
accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions, zero_division=0)
recall = recall_score(y_test, predictions, zero_division=0)
f1 = f1_score(y_test, predictions, zero_division=0)
roc_auc = roc_auc_score(y_test, probabilities)

print("\n========== CLASSIFICATION RESULTS ==========")
print("Accuracy :", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall   :", round(recall, 4))
print("F1 Score :", round(f1, 4))
print("ROC-AUC  :", round(roc_auc, 4))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Normal Demand", "High Demand"],
    zero_division=0
))

print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))

# Save model
joblib.dump(
    model,
    "models/ev_demand_classifier.pkl"
)

print("\nClassification Model Saved Successfully!")