import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, classification_report
import joblib

# Step 1: Load dataset
df = pd.read_csv("../data/emails.csv")

# Step 2: Features & labels
X = df['email_text']
y = df['label']

# Step 3: Convert text → TF-IDF features
vectorizer = TfidfVectorizer(stop_words='english')
X_vec = vectorizer.fit_transform(X)

# Step 4: Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_vec, y, test_size=0.2, random_state=42)

# Step 5: Train models
nb = MultinomialNB()
nb.fit(X_train, y_train)
y_pred_nb = nb.predict(X_test)

svm = LinearSVC()
svm.fit(X_train, y_train)
y_pred_svm = svm.predict(X_test)

# Step 6: Evaluation
print("Naive Bayes Results:")
print("Accuracy:", accuracy_score(y_test, y_pred_nb))
print("Precision:", precision_score(y_test, y_pred_nb, pos_label="spam"))
print("Recall:", recall_score(y_test, y_pred_nb, pos_label="spam"))
print(classification_report(y_test, y_pred_nb))

print("\nSVM Results:")
print("Accuracy:", accuracy_score(y_test, y_pred_svm))
print("Precision:", precision_score(y_test, y_pred_svm, pos_label="spam"))
print("Recall:", recall_score(y_test, y_pred_svm, pos_label="spam"))
print(classification_report(y_test, y_pred_svm))

# Step 7: Save models
joblib.dump(nb, "../models/naive_bayes_model.pkl")
joblib.dump(svm, "../models/svm_model.pkl")
joblib.dump(vectorizer, "../models/vectorizer.pkl")

print("\n✅ Models saved successfully!")
