import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

from pathlib import Path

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

# Use a sample for faster SHAP analysis
X_sample = X.sample(
    n=min(200, len(X)),
    random_state=42
)

# Function to explain a model
def explain_model(model_path, model_name):

    print(f"\nLoading {model_name}...")

    model = joblib.load(model_path)

    preprocessor = model.named_steps["preprocessor"]

    estimator_name = (
        "regressor"
        if "regressor" in model.named_steps
        else "classifier"
    )

    estimator = model.named_steps[estimator_name]

    X_transformed = preprocessor.transform(X_sample)

    feature_names = preprocessor.get_feature_names_out()

    X_transformed = pd.DataFrame(
        X_transformed,
        columns=feature_names
    )

    print(f"Calculating SHAP values for {model_name}...")

    explainer = shap.TreeExplainer(estimator)

    shap_values = explainer.shap_values(X_transformed)

    # Handle binary classification output
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    if len(shap_values.shape) == 3:
        shap_values = shap_values[:, :, 1]

    # SHAP Summary Plot
    plt.figure(figsize=(12, 8))

    shap.summary_plot(
        shap_values,
        X_transformed,
        show=False,
        max_display=15
    )

    plt.title(f"{model_name} - SHAP Summary")

    plt.tight_layout()

    summary_path = OUTPUT_DIR / f"{model_name.lower()}_shap_summary.png"

    plt.savefig(summary_path, dpi=300, bbox_inches="tight")

    plt.close()

    # SHAP Bar Plot
    plt.figure(figsize=(12, 8))

    shap.summary_plot(
        shap_values,
        X_transformed,
        plot_type="bar",
        show=False,
        max_display=15
    )

    plt.title(f"{model_name} - SHAP Feature Importance")

    plt.tight_layout()

    bar_path = OUTPUT_DIR / f"{model_name.lower()}_shap_importance.png"

    plt.savefig(bar_path, dpi=300, bbox_inches="tight")

    plt.close()

    print(f"{model_name} SHAP analysis completed!")

    print("Saved:", summary_path)
    print("Saved:", bar_path)


# Regression SHAP
explain_model(
    REGRESSION_MODEL_PATH,
    "Regression"
)

# Classification SHAP
explain_model(
    CLASSIFICATION_MODEL_PATH,
    "Classification"
)

print("\nAll SHAP Analysis Completed Successfully!")