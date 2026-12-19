
import pandas as pd

# Load EV Charging Dataset
file_path = "data/ChargingRecords.csv"

df = pd.read_csv(file_path)

# Display dataset information
print("Dataset Loaded Successfully!")
print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nMissing Values:")
print(df.isnull().sum())


import pandas as pd

# Load EV Charging Dataset
file_path = "data/Charging Records.csv"

df = pd.read_csv(file_path)

# Display dataset information
print("Dataset Loaded Successfully!")
print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nMissing Values:")
print(df.isnull().sum())


import pandas as pd

# Load dataset
df = pd.read_csv("data/ChargingRecords.csv")

print("Before Data Cleaning:")
print("Dataset Shape:", df.shape)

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
print("After Data Cleaning:")
print("Dataset Shape:", df.shape)
