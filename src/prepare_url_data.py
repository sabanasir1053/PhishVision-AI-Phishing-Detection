import os
import pandas as pd

from sklearn.model_selection import train_test_split

# Load dataset
data = pd.read_csv(
    "datasets/urls.csv",
    low_memory=False
)

# Required columns
if "url" not in data.columns or "label" not in data.columns:
    raise ValueError(
        f"Required columns missing. Found: {data.columns.tolist()}"
    )

# Remove missing values
data = data.dropna(subset=["url", "label"])

# Remove duplicates
data = data.drop_duplicates(subset=["url"])

# Convert labels
data["label"] = pd.to_numeric(
    data["label"],
    errors="coerce"
)

data = data.dropna(subset=["label"])

data["label"] = data["label"].astype(int)

# Verify labels
if not set(data["label"].unique()).issubset({0, 1}):
    raise ValueError("Unexpected label values.")

# Remove unnecessary metadata
metadata = [
    "source",
    "canonical_url",
    "first_seen",
    "last_seen",
    "collected_at"
]

data = data.drop(
    columns=metadata,
    errors="ignore"
)

# Keep valid records
data = data.reset_index(drop=True)

# Separate classes
print("\nLabel Distribution:")
print(data["label"].value_counts())

# Stratified split
train_data, test_data = train_test_split(
    data,
    test_size=0.20,
    random_state=42,
    stratify=data["label"]
)

# Save datasets
os.makedirs("datasets", exist_ok=True)

data.to_csv(
    "datasets/urls_prepared.csv",
    index=False
)

train_data.to_csv(
    "datasets/url_train.csv",
    index=False
)

test_data.to_csv(
    "datasets/url_test.csv",
    index=False
)

print("\nDataset Preparation Completed!")

print("Total Records:", len(data))
print("Training Records:", len(train_data))
print("Testing Records:", len(test_data))

print("\nTraining Labels:")
print(train_data["label"].value_counts())

print("\nTesting Labels:")
print(test_data["label"].value_counts())