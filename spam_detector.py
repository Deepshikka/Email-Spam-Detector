from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

emails = [
    "Congratulations! You won a free prize",
    "Win money now, click this link",
    "Meeting is scheduled for tomorrow",
    "Please submit the assignment today",
    "You have won a lottery",
    "Can you send me the project report?"
]
labels = ["spam", "spam", "not spam", "not spam", "spam", "not spam"]

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(emails)

model = MultinomialNB()
model.fit(X, labels)

print("Email Spam Detector")
text = input("Enter an email: ")
prediction = model.predict(vectorizer.transform([text]))[0]
print("Prediction:", prediction.upper())
