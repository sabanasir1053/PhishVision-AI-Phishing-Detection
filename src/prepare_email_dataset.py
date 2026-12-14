
import pandas as pd
import os

# Load datasets
enron = pd.read_csv("datasets/Enron.csv")
nazario = pd.read_csv("datasets/Nazario.csv")

# Prepare Enron emails
enron_data = pd.DataFrame({
    "email_text": (
        enron["subject"].fillna("").astype(str)
        + " "
        + enron["body"].fillna("").astype(str)
    ),
    "label": enron["label"]
})

# Prepare Nazario emails
nazario_data = pd.DataFrame({
    "email_text": (
        nazario["subject"].fillna("").astype(str)
        + " "
        + nazario["body"].fillna("").astype(str)
    ),
    "label": nazario["label"]
})

# Combine datasets
combined = pd.concat(
    [enron_data, nazario_data],
    ignore_index=True
)

# Remove empty emails
combined["email_text"] = combined["email_text"].str.strip()

combined = combined[
    combined["email_text"].str.len() > 0
]

# Remove missing labels
combined = combined.dropna(subset=["label"])

# Validate labels
combined["label"] = pd.to_numeric(
    combined["label"], errors="coerce"
)

combined = combined.dropna(subset=["label"])
combined["label"] = combined["label"].astype(int)

if not combined["label"].isin([0, 1]).all():
    raise ValueError("Invalid labels found!")

# Remove duplicate emails
combined = combined.drop_duplicates(
    subset=["email_text"]
)

# Save final dataset
os.makedirs("datasets", exist_ok=True)

combined.to_csv(
    "datasets/emails.csv",
    index=False
)

print("\nEMAIL DATASET PREPARED!")
print("Total emails:", len(combined))

print("\nLabel distribution:")
print(combined["label"].value_counts())

print("\nSaved: datasets/emails.csv")
