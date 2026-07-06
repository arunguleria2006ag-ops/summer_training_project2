# California Housing Price Prediction

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# ------------------------------------
# Load Dataset
# ------------------------------------

housing = fetch_california_housing()

# Convert dataset into DataFrame
df = pd.DataFrame(housing.data, columns=housing.feature_names)

# Add target column
df["HouseValue"] = housing.target

print("First 5 Rows of Dataset")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

# ------------------------------------
# Features and Target
# ------------------------------------

X = df.drop("HouseValue", axis=1)
y = df["HouseValue"]

# ------------------------------------
# Train-Test Split
# ------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ------------------------------------
# Feature Scaling
# ------------------------------------

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ------------------------------------
# Train Linear Regression Model
# ------------------------------------

model = LinearRegression()

model.fit(X_train, y_train)

# ------------------------------------
# Make Predictions
# ------------------------------------

y_pred = model.predict(X_test)

# ------------------------------------
# Evaluate Model
# ------------------------------------

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation")
print("----------------------------")
print("Mean Squared Error (MSE):", mse)
print("R2 Score:", r2)

# ------------------------------------
# Display Actual vs Predicted Values
# ------------------------------------

results = pd.DataFrame({
    "Actual House Value": y_test.values,
    "Predicted House Value": y_pred
})

print("\nFirst 10 Predictions")
print(results.head(10))

# ------------------------------------
# Plot Actual vs Predicted Graph
# ------------------------------------

plt.figure(figsize=(8, 6))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual House Value")
plt.ylabel("Predicted House Value")
plt.title("Actual vs Predicted House Values")

plt.show()