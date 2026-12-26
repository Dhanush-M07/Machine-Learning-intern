import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier  
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt   

# Load dataset
iris = load_iris() 

# Display dataset information 

X= iris.data
y= iris.target  

print("Feature")
print(X[:5])
print("Target")
print(y[:5])

print("Flower Names")
print(iris.target_names)

# Split dataset into training and testing 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("\nTraining data:", X_train.shape)
print("\nTesting data:", X_test.shape)

# Create Decision Tree model
model = DecisionTreeClassifier(random_state=42)

# Train the model
model.fit(X_train, y_train)
print("\nModel trained successfully!")

# Predict test data
y_pred = model.predict(X_test)
print("Actual values:")
print(y_test)   
print("\nPredictions:")
print(y_pred)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy * 100, "%") 

#new feature 

new_flower=[[5.3, 2.0, 1.4, 0.5]] 
prediction_new_flower= model.predict(new_flower)
print("\nNew Flower Prediction:")
print(iris.target_names[prediction_new_flower][0])  