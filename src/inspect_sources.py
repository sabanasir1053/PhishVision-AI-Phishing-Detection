
import pandas as pd

files = [
    "datasets/Enron.csv",
    "datasets/Nazario.csv"
]

for file in files:
    print("\nFILE:", file)

    try:
        data = pd.read_csv(file)

        print("Total records:", len(data))
        print("Columns:", data.columns.tolist())

        print("\nFirst 3 records:")
        print(data.head(3).to_string())

    except Exception as e:
        print("Error:", e)
