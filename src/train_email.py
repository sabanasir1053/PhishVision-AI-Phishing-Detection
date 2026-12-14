
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Load dataset
data = pd.read_csv("datasets/emails.csv")

# Clean dataset
data = data.dropna(subset=["email_text", "label"])
data = data.drop_duplicates(subset=["email_text"])

X = data["email_text"].astype(str)
y = data["label"].astype(int)

# Check both classes
if y.nunique() != 2:
    raise ValueError(
        "Dataset must contain both labels 0 and 1."
    )

print("Total emails:", len(data))
print("\nLabel distribution:")
print(y.value_counts())

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# TF-IDF
vectorizer = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2),
    stop_words="english"
)

X_train_vector = vectorizer.fit_transform(X_train)
X_test_vector = vectorizer.transform(X_test)

# Train model
model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)

model.fit(X_train_vector, y_train)

# Predictions
predictions = model.predict(X_test_vector)

# Evaluation
print("\nAccuracy:")
print(accuracy_score(y_test, predictions))

print("\nClassification Report:")
print(classification_report(y_test, predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

# Save model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/email_model.pkl")
joblib.dump(vectorizer, "models/email_vectorizer.pkl")

print("\nEmail model saved successfully!")
