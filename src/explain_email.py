
import os
import joblib
import shap
import matplotlib.pyplot as plt

# =====================================
# 1. Load trained model
# =====================================

model = joblib.load("models/email_model.pkl")

vectorizer = joblib.load(
    "models/email_vectorizer.pkl"
)

# =====================================
# 2. Test email
# =====================================

email_text = """
Your account has been suspended.
Click here immediately to verify your password.
"""

email_vector = vectorizer.transform([email_text])

# =====================================
# 3. Find phishing class
# =====================================

class_index = list(model.classes_).index(1)

# =====================================
# 4. Word contributions
# =====================================

feature_names = vectorizer.get_feature_names_out()

if len(model.classes_) == 2:
    coefficients = model.coef_[0]
else:
    coefficients = model.coef_[class_index]

contributions = (
    email_vector.toarray()[0] * coefficients
)

results = sorted(
    zip(feature_names, contributions),
    key=lambda item: abs(item[1]),
    reverse=True
)

print("\nEMAIL EXPLANATION")
print("=================")

print("\nImportant words and contributions:")

for word, score in results[:10]:
    print(word, ":", round(float(score), 4))

# =====================================
# 5. SHAP Linear Explainer
# =====================================

background_texts = [
    "Hello, how are you?",
    "Meeting scheduled for tomorrow.",
    "Please find the attached report.",
    "Your account needs verification.",
    "Thank you for your response."
]

background = vectorizer.transform(background_texts)

explainer = shap.LinearExplainer(
    model,
    background
)

shap_values = explainer(email_vector)

# =====================================
# 6. Save SHAP graph
# =====================================

os.makedirs("results", exist_ok=True)

shap.plots.waterfall(
    shap_values[0, :, class_index]
    if len(model.classes_) > 2
    else shap_values[0],
    max_display=10,
    show=False
)

plt.savefig(
    "results/email_shap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# =====================================
# 7. Final prediction
# =====================================

prediction = model.predict(email_vector)[0]

probability = model.predict_proba(
    email_vector
)[0][class_index]

print("\nFINAL EMAIL RESULT")
print("=================")

print(
    "Prediction:",
    "Phishing" if prediction == 1 else "Legitimate"
)

print(
    "Phishing Probability:",
    round(float(probability) * 100, 2),
    "%"
)

print("\nSHAP explanation saved successfully!")
print("Location: results/email_shap.png")
