# Import libraries
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt

print("SVM Digit Recognition Started!")

# Load dataset
digits = load_digits()

X = digits.data
y = digits.target

print("Dataset loaded successfully!")
print("Dataset shape:", X.shape)

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

# Create SVM model
model = SVC(kernel='linear')

# Train the model
print("Training model...")
model.fit(X_train, y_train)

print("Model training completed!")

# Predict test data
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")

# Predict a single digit
prediction = model.predict([X_test[0]])

print("\nActual Digit:", y_test[0])
print("Predicted Digit:", prediction[0])

# Display handwritten digit
plt.imshow(
    X_test[0].reshape(8, 8),
    cmap='gray'
)

plt.title("Predicted Digit: " + str(prediction[0]))
plt.show()

print("Program completed successfully!")