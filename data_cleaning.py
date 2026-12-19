import pandas as pd

# Load dataset
df = pd.read_csv("data/ChargingRecords.csv")

print("Original Dataset Shape:", df.shape)

# Remove duplicate records
df = df.drop_duplicates()

# Convert datetime columns
df["StartDatetime"] = pd.to_datetime(df["StartDatetime"])
df["EndDatetime"] = pd.to_datetime(df["EndDatetime"])

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Save cleaned dataset
df.to_csv("data/cleaned_ev_charging_data.csv", index=False)

print("\nData Cleaning Completed Successfully!")
print("Cleaned Dataset Shape:", df.shape)
print("Cleaned dataset saved successfully!")