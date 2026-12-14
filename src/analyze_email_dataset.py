
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load final email dataset
data = pd.read_csv("datasets/emails.csv")

print("EMAIL DATASET ANALYSIS")

# Dataset information
print("\nTotal emails:", len(data))

print("\nColumns:")
print(data.columns.tolist())

# Missing values
print("\nMissing values:")
print(data.isnull().sum())

# Duplicate emails
print("\nDuplicate emails:")
print(data.duplicated(subset=["email_text"]).sum())

# Label distribution
print("\nLabel distribution:")
print(data["label"].value_counts())

# Count emails
legitimate = (data["label"] == 0).sum()
phishing = (data["label"] == 1).sum()

print("\nLegitimate emails:", legitimate)
print("Phishing emails:", phishing)

# Create graphs folder
os.makedirs("results", exist_ok=True)

# Visualize dataset
plt.figure(figsize=(8, 5))

sns.countplot(
    data=data,
    x="label",
    hue="label",
    palette="Set2",
    legend=False
)

plt.xticks([0, 1], ["Legitimate", "Phishing"])
plt.title("Email Dataset Distribution")
plt.xlabel("Email Category")
plt.ylabel("Number of Emails")

plt.savefig("results/email_distribution.png")
plt.show()

print("\nGraph saved successfully!")
print("File: results/email_distribution.png")
