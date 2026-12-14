
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from url_features import extract_features


# 1. Load dataset
print("Loading URL dataset...")

data = pd.read_csv("datasets/urls.csv")

data = data.dropna(subset=["url", "label"])
data = data.drop_duplicates(subset=["url"])

# 2. Extract URL features
print("Extracting URL features...")

X = pd.DataFrame(
    [extract_features(url) for url in data["url"]]
)

y = data["label"].astype(int)

print("Total records:", len(data))
print("Feature count:", X.shape[1])

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# 4. Create Random Forest model
print("\nTraining Random Forest model...")

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

# 5. Train model
model.fit(X_train, y_train)

# 6. Make predictions
predictions = model.predict(X_test)

# 7. Evaluate model
print("\n========== MODEL EVALUATION ==========")

print(
    "Accuracy:",
    accuracy_score(y_test, predictions)
)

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

# 8. Save trained model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/url_model.pkl")

joblib.dump(
    list(X.columns),
    "models/url_features.pkl"
)

print("\nModel saved successfully!")
