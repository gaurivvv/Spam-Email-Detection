import joblib

# Load saved models and vectorizer
nb = joblib.load("../models/naive_bayes_model.pkl")
vectorizer = joblib.load("../models/vectorizer.pkl")

# Example emails to test
emails = [
    "Win a brand new car for free!!!",
    "Reminder: your meeting is scheduled at 10 AM tomorrow",
    "Congratulations, you have won 1 crore lottery, click the link now!"
]

# Predict
for email in emails:
    email_vec = vectorizer.transform([email])
    prediction = nb.predict(email_vec)[0]
    print(f"Email: {email}\nPrediction: {prediction}\n")
