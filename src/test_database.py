
from src.database import (
    create_table,
    save_scan,
    get_history
)

create_table()

save_scan(
    "URL",
    "https://example.com",
    "Legitimate",
    5.5,
    "Low"
)

records = get_history()

print("\nSCAN HISTORY")
print("====================")

for record in records:

    print("ID:", record["id"])
    print("Type:", record["scan_type"])
    print("Prediction:", record["prediction"])
    print("Probability:", record["phishing_probability"])
    print("Risk:", record["risk_level"])
    print("--------------------")
