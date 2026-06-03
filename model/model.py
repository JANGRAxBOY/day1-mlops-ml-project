import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib

# Load dataset
data = pd.read_csv("Data/house_data.csv")

# Display dataset information
print("Dataset Preview:")
print(data.head())

print("\nData Types:")
print(data.dtypes)

print("\nMissing Values:")
print(data.isnull().sum())

# Convert columns to numeric (invalid values become NaN)
data["area"] = pd.to_numeric(data["area"], errors="coerce")
data["price"] = pd.to_numeric(data["price"], errors="coerce")

# Remove rows with missing/invalid values
data = data.dropna(subset=["area", "price"])

# Features and target
x = data[["area"]]
y = data["price"]

# Train model
model = LinearRegression()
model.fit(x, y)

# Save model
joblib.dump(model, "model.pkl")

print("\nModel trained completed and ran successfully!")
print("Model saved as model.pkl, added to github repository")