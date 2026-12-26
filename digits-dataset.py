import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# Load dataset
digits = load_digits()

X = digits.data
y = digits.target

# Display dataset information
print("Dataset Shape:", X.shape)
print("Target Shape:", y.shape)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create Machine Learning model
model = RandomForestClassifier(random_state=42)

# Train model
model.fit(X_train, y_train)

# Predict test data
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy * 100, "%")

#Predict one digit
prediction = model.predict([X_test[0]])

print("Actual Digit:", y_test[0])
print("Predicted Digit:", prediction[0])

# Display digit image
plt.imshow(X_test[0].reshape(8, 8), cmap="gray")
plt.title(f"Predicted Digit: {prediction[0]}")
plt.show()