import pandas as pd
import joblib
import numpy as np

from pathlib import Path
from lime.lime_tabular import LimeTabularExplainer

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "cleaned_ev_charging_data.csv"

REGRESSION_MODEL_PATH = BASE_DIR / "models" / "ev_demand_model.pkl"

CLASSIFICATION_MODEL_PATH = BASE_DIR / "models" / "ev_demand_classifier.pkl"

OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

# Create time features
df["StartDatetime"] = pd.to_datetime(df["StartDatetime"])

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

# Convert categorical features to string
categorical_features = [
    "ChargerCompany",
    "Location",
    "ChargerType"
]

X = X.copy()

for col in categorical_features:
    X[col] = X[col].astype(str)

# Convert all features into numerical format
X_encoded = pd.get_dummies(
    X,
    columns=categorical_features,
    dtype=float
)

X_encoded = X_encoded.astype(float)

feature_names = X_encoded.columns.tolist()

# Sample data for LIME
X_sample = X_encoded.sample(
    n=min(1000, len(X_encoded)),
    random_state=42
)

# Function for LIME analysis
def explain_model(model_path, model_name):

    print(f"\nLoading {model_name}...")

    model = joblib.load(model_path)

    explainer = LimeTabularExplainer(
        training_data=X_sample.values,
        feature_names=feature_names,
        mode="regression" if model_name == "Regression" else "classification",
        discretize_continuous=True,
        random_state=42
    )

    # Prediction function
    def predict_function(data):

        input_df = pd.DataFrame(
            data,
            columns=feature_names
        )

        # Restore original input format
        for col in categorical_features:
            prefix = col + "_"

            matching_columns = [
                c for c in feature_names
                if c.startswith(prefix)
            ]

            input_df[col] = input_df[matching_columns].idxmax(
                axis=1
            ).str.replace(prefix, "", regex=False)

        for col in categorical_features:
            input_df.drop(
                columns=[
                    c for c in input_df.columns
                    if c.startswith(col + "_")
                ],
                inplace=True,
                errors="ignore"
            )

        input_df = input_df[features]

        if model_name == "Regression":
            return model.predict(input_df)

        return model.predict_proba(input_df)

    # Select one sample
    instance = X_sample.iloc[0].values

    print(f"Generating LIME explanation for {model_name}...")

    explanation = explainer.explain_instance(
        data_row=instance,
        predict_fn=predict_function,
        num_features=15,
        num_samples=2000
    )

    # Save explanation as HTML
    html_path = OUTPUT_DIR / f"{model_name.lower()}_lime_explanation.html"

    explanation.save_to_file(str(html_path))

    # Save explanation as PNG
    fig = explanation.as_pyplot_figure()

    import matplotlib.pyplot as plt

    fig.tight_layout()

    png_path = OUTPUT_DIR / f"{model_name.lower()}_lime_explanation.png"

    fig.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"{model_name} LIME analysis completed!")

    print("Saved:", html_path)
    print("Saved:", png_path)


# Regression LIME
explain_model(
    REGRESSION_MODEL_PATH,
    "Regression"
)

# Classification LIME
explain_model(
    CLASSIFICATION_MODEL_PATH,
    "Classification"
)

print("\nAll LIME Analysis Completed Successfully!")