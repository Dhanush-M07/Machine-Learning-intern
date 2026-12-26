import numpy as np 
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report 

#load dataset   

data ={
    'work_time':[2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    'completion_task':[3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
    'result_task':['Hold', 'Hold', 'Hold', 'Hold', 'Hold', 'Pass', 'Pass', 'Pass', 'Pass', 'Pass']
}

#Dataframe creation

df = pd.DataFrame(data) 

print("Dataset:")
print(df)   

#input and output features

X = df[['work_time', 'completion_task']]
y = df['result_task']   

#model creation 

model = DecisionTreeClassifier(random_state=42)

#train model 

model.fit(X, y)

#input

work_time = float(input("Enter hours worked: "))
completion_task = float(input("Enter tasks completed: "))

#prediction

prediction = model.predict([[work_time, completion_task ]])
print("Prediction:", prediction[0])




