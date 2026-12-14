
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load prepared dataset
data = pd.read_csv("datasets/urls.csv")

# 1. Display dataset information
print("========== DATASET INFORMATION ==========")

print("Total rows:", len(data))
print("Total columns:", len(data.columns))

print("\nColumn names:")
print(data.columns.tolist())

# 2. Display first five records
print("\n========== FIRST FIVE RECORDS ==========")
print(data.head())

# 3. Check missing values
print("\n========== MISSING VALUES ==========")
print(data.isnull().sum())

# 4. Check duplicate URLs
print("\n========== DUPLICATE RECORDS ==========")
print(data.duplicated(subset=["url"]).sum())

# 5. Display label distribution
print("\n========== LABEL DISTRIBUTION ==========")

print(data["label"].value_counts())

print("\nPercentage distribution:")
print(data["label"].value_counts(normalize=True) * 100)

# 6. Visualize dataset
sns.set_theme(style="whitegrid")

plt.figure(figsize=(8, 5))

sns.countplot(
    data=data,
    x="label",
    hue="label",
    palette=["green", "red"],
    legend=False
)

plt.title("Legitimate vs Phishing URLs")
plt.xlabel("URL Label (0 = Legitimate, 1 = Phishing)")
plt.ylabel("Number of URLs")

plt.xticks([0, 1], ["Legitimate", "Phishing"])

plt.tight_layout()

plt.savefig("datasets/url_distribution.png")

plt.show()

print("\nGraph saved successfully!")
