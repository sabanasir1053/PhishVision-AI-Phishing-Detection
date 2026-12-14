import os
import joblib
import pandas as pd

from url_features import extract_features

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

print("Loading combined URL dataset...")

data = pd.read_csv("datasets/combined_urls.csv")

data = data.dropna(subset=["url", "label"])

X = pd.DataFrame(
    [extract_features(url) for url in data["url"]]
)

y = data["label"].astype(int)

print("\n========== DATASET INFORMATION ==========")
print("Total records:", len(data))
print("Feature count:", X.shape[1])
print("Training labels:\n", y.value_counts())

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

print("\nTraining Random Forest model...")

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("\n========== MODEL EVALUATION ==========")

print("Accuracy:", accuracy_score(y_test, predictions))
print("Precision:", precision_score(y_test, predictions))
print("Recall:", recall_score(y_test, predictions))
print("F1 Score:", f1_score(y_test, predictions))

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        target_names=["Legitimate", "Phishing"]
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/url_model_candidate.pkl"
)

joblib.dump(
    list(X.columns),
    "models/url_features_candidate.pkl"
)

print("\nCandidate model saved successfully!")
print("Existing URL model remains unchanged.")
