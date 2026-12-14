
import pandas as pd

# Load original dataset
data = pd.read_csv(
    "datasets/PhiUSIIL_Phishing_URL_Dataset.csv"
)

print("Original dataset loaded!")
print("Dataset shape:", data.shape)
print("Available columns:", data.columns.tolist())

# Select required columns
data = data[["URL", "label"]].copy()

# Rename columns according to our project
data.rename(
    columns={"URL": "url"},
    inplace=True
)

# Remove missing values and duplicate URLs
data.dropna(subset=["url", "label"], inplace=True)
data.drop_duplicates(subset=["url"], inplace=True)

# Convert original labels to project labels
# Original: 0 = Phishing, 1 = Legitimate
# Project:  0 = Legitimate, 1 = Phishing

data["label"] = data["label"].map({
    0: 1,
    1: 0
})

# Check labels
if data["label"].isna().any():
    raise ValueError("Unexpected labels found in dataset!")

data["label"] = data["label"].astype(int)

# Save prepared dataset
data.to_csv("datasets/urls.csv", index=False)

print("\nDataset prepared successfully!")
print("\nFinal dataset shape:", data.shape)
print("\nLabel distribution:")
print(data["label"].value_counts())

print("\nSaved as datasets/urls.csv")
