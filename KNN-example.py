
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.neighbors import KNeighborsClassifier

# Training dataset
emails = [
    "Win a free iPhone now",
    "Congratulations you won a lottery",
    "Claim your free prize",
    "Get money quickly",
    "Limited offers click now",
    "Let's meet tomorrow",
    "Please send me the notes",
    "Are you coming to college",
    "Your assignment is completed"
]

# Labels: 1 = Spam, 0 = Not Spam
labels = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]

# Convert text into numbers
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(emails)

# Create KNN model
model = KNeighborsClassifier(n_neighbors=3)

# Train model
model.fit(X, labels)

print("SPAM EMAIL DETECTION")

while True:
    user_email = input("\nEnter your email message (or type exit): ")

    if user_email.lower() == "exit":
        print("Program stopped!")
        break

   
    new_email = vectorizer.transform([user_email])

    prediction = model.predict(new_email)

    if prediction[0] == 1:
        print("Result: SPAM EMAIL")
    else:
        print("Result: NOT SPAM")
