

import pandas as pd

files = [
    "datasets/Enron.csv",
    "datasets/Nazario.csv"
]

for file in files:

    print("\n==========", file, "==========")

    data = pd.read_csv(file)

    print("Shape:", data.shape)

    print("Columns:")
    print(data.columns.tolist())

    print("\nFirst 3 records:")
    print(data.head(3))
