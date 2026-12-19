import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load cleaned dataset
df = pd.read_csv("data/cleaned_ev_charging_data.csv")

# Create output folder
output_folder = Path("outputs")
output_folder.mkdir(exist_ok=True)

# Graph 1: EV Charging Demand Distribution
plt.figure(figsize=(8, 5))
plt.hist(df["Demand"], bins=30, edgecolor="black")
plt.title("EV Charging Demand Distribution")
plt.xlabel("Charging Demand")
plt.ylabel("Frequency")
plt.savefig(output_folder / "demand_distribution.png")
plt.show()

# Graph 2: Demand by Location
location_demand = df.groupby("Location")["Demand"].mean()

plt.figure(figsize=(8, 5))
location_demand.plot(kind="bar")
plt.title("Average EV Charging Demand by Location")
plt.xlabel("Location")
plt.ylabel("Average Demand")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(output_folder / "demand_by_location.png")
plt.show()

# Graph 3: Demand by Charger Type
charger_demand = df.groupby("ChargerType")["Demand"].mean()

plt.figure(figsize=(8, 5))
charger_demand.plot(kind="bar")
plt.title("Average Demand by Charger Type")
plt.xlabel("Charger Type")
plt.ylabel("Average Demand")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(output_folder / "demand_by_charger_type.png")
plt.show()

print("Data Visualization Completed Successfully!")
print("All 3 graphs saved in outputs folder.")