import os
import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt

from pathlib import Path
from urllib.parse import urlparse


# =====================================
# 1. IMPORT PROJECT MODULES
# =====================================

try:
    # When running: python src/explain_url.py
    from url_features import extract_features
    from threat_intelligence import check_urlhaus

except ImportError:
    # When importing as a package
    from src.url_features import extract_features
    from src.threat_intelligence import check_urlhaus


# =====================================
# 2. PROJECT PATHS
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "url_model.pkl"

FEATURE_PATH = BASE_DIR / "models" / "url_features.pkl"

TRUSTED_PATH = BASE_DIR / "datasets" / "trusted_domains.txt"

RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)


# =====================================
# 3. LOAD TRAINED MODEL
# =====================================

model = joblib.load(MODEL_PATH)

feature_names = joblib.load(FEATURE_PATH)

print("URL model loaded successfully!")


# =====================================
# 4. LOAD TRUSTED DOMAINS
# =====================================

TRUSTED_DOMAINS = set()

if TRUSTED_PATH.exists():

    with open(
        TRUSTED_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            domain = line.strip().lower().rstrip(".")

            if domain and not domain.startswith("#"):

                TRUSTED_DOMAINS.add(domain)

print(
    "Trusted domain entries loaded:",
    len(TRUSTED_DOMAINS)
)


# =====================================
# 5. TRUSTED DOMAIN CHECK
# =====================================

def is_trusted_domain(url):

    hostname = urlparse(url).hostname

    if not hostname:
        return False

    hostname = hostname.lower().rstrip(".")

    return any(
        hostname == domain
        or hostname.endswith("." + domain)
        for domain in TRUSTED_DOMAINS
    )


# =====================================
# 6. TEST URL
# =====================================

test_url = "http://example-login.com"


# =====================================
# 7. EXTRACT URL FEATURES
# =====================================

features = extract_features(test_url)

X = pd.DataFrame(
    [features],
    columns=feature_names
)


# =====================================
# 8. MACHINE LEARNING PREDICTION
# =====================================

classes = list(model.classes_)

if 1 not in classes:

    raise ValueError(
        "Phishing class 1 not found in model classes."
    )

phishing_class = 1

class_index = classes.index(phishing_class)

model_prediction = model.predict(X)[0]

probabilities = model.predict_proba(X)[0]

phishing_probability = float(
    probabilities[class_index]
) * 100

legitimate_probability = (
    100 - phishing_probability
)


# =====================================
# 9. TRUSTED DOMAIN VERIFICATION
# =====================================

trusted = is_trusted_domain(test_url)


# =====================================
# 10. URLHAUS THREAT INTELLIGENCE
# =====================================

try:

    urlhaus_result = check_urlhaus(test_url)

    urlhaus_status = urlhaus_result.get(
        "status",
        "ERROR"
    )

    urlhaus_source = urlhaus_result.get(
        "source",
        "UNKNOWN"
    )

    urlhaus_threat = urlhaus_result.get(
        "threat",
        "Unknown"
    )

    urlhaus_message = urlhaus_result.get(
        "message",
        "No additional information."
    )

except Exception as error:

    urlhaus_status = "ERROR"

    urlhaus_source = "UNAVAILABLE"

    urlhaus_threat = "Unknown"

    urlhaus_message = str(error)


# =====================================
# 11. FINAL HYBRID CLASSIFICATION
# =====================================

# Priority 1: URLhaus confirmed malicious URL

if urlhaus_status == "FOUND":

    final_prediction = "Phishing"

    final_phishing_probability = 100.0

    final_legitimate_probability = 0.0

    final_reason = (
        "URL confirmed malicious by URLhaus threat intelligence."
    )


# Priority 2: Trusted domain

elif trusted:

    final_prediction = "Legitimate"

    final_phishing_probability = 0.0

    final_legitimate_probability = 100.0

    final_reason = (
        "Trusted domain or subdomain match."
    )


# Priority 3: Machine learning classification

else:

    final_phishing_probability = round(
        phishing_probability,
        2
    )

    final_legitimate_probability = round(
        legitimate_probability,
        2
    )

    if phishing_probability >= 70:

        final_prediction = "Phishing"

        final_reason = (
            "Machine learning model detected high phishing probability."
        )

    elif phishing_probability >= 40:

        final_prediction = "Suspicious"

        final_reason = (
            "Machine learning model detected suspicious URL characteristics."
        )

    else:

        final_prediction = "Suspicious"

        final_reason = (
            "URL is not in the trusted-domain database "
            "or confirmed malicious by URLhaus. "
            "Further verification is recommended."
        )


# =====================================
# 12. SHAP EXPLAINABILITY
# =====================================

explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(X)


# Handle different SHAP output formats

if isinstance(shap_values, list):

    phishing_values = shap_values[class_index][0]

elif len(shap_values.shape) == 3:

    phishing_values = shap_values[0, :, class_index]

else:

    phishing_values = shap_values[0]


# =====================================
# 13. SHAP BASE VALUE
# =====================================

base_values = explainer.expected_value

if hasattr(base_values, "tolist"):

    base_values = base_values.tolist()


if isinstance(base_values, (int, float)):

    base_value = float(base_values)

else:

    base_value = float(
        base_values[class_index]
    )


# =====================================
# 14. EXPLAINABLE AI REPORT
# =====================================

print("\n======================================")

print("       URL EXPLAINABLE AI REPORT")

print("======================================")


print("\nURL:", test_url)


# =====================================
# MACHINE LEARNING RESULTS
# =====================================

print("\nMACHINE LEARNING RESULTS")

print("--------------------------------------")

print("Raw ML Prediction:", model_prediction)

print(
    "ML Legitimate Probability:",
    round(legitimate_probability, 2),
    "%"
)

print(
    "ML Phishing Probability:",
    round(phishing_probability, 2),
    "%"
)


# =====================================
# TRUSTED DOMAIN RESULTS
# =====================================

print("\nTRUSTED DOMAIN VERIFICATION")

print("--------------------------------------")

print("Trusted Domain:", trusted)


# =====================================
# URLHAUS RESULTS
# =====================================

print("\nURLHAUS THREAT INTELLIGENCE")

print("--------------------------------------")

print("Detection Status:", urlhaus_status)

print("Detection Source:", urlhaus_source)

print("Threat:", urlhaus_threat)

print("Message:", urlhaus_message)


# =====================================
# FINAL HYBRID RESULTS
# =====================================

print("\nFINAL HYBRID SYSTEM RESULTS")

print("--------------------------------------")

print("Final Prediction:", final_prediction)

print(
    "Final Legitimate Probability:",
    round(final_legitimate_probability, 2),
    "%"
)

print(
    "Final Phishing Probability:",
    round(final_phishing_probability, 2),
    "%"
)

print("Risk Level:")

if final_prediction == "Phishing":

    print("High")

elif final_prediction == "Suspicious":

    print("Medium")

else:

    print("Low")


print("Reason:", final_reason)


# =====================================
# 15. SHAP FEATURE CONTRIBUTIONS
# =====================================

print("\nIMPORTANT URL FEATURES")

print("--------------------------------------")

contributions = sorted(
    zip(feature_names, phishing_values),
    key=lambda item: abs(float(item[1])),
    reverse=True
)


for feature, value in contributions:

    print(
        feature,
        ":",
        round(float(value), 4)
    )


# =====================================
# 16. SHAP WATERFALL GRAPH
# =====================================

explanation = shap.Explanation(

    values=phishing_values,

    base_values=base_value,

    data=X.iloc[0].values,

    feature_names=feature_names

)


shap.plots.waterfall(

    explanation,

    max_display=11,

    show=False

)


plt.savefig(

    RESULTS_DIR / "url_shap.png",

    dpi=300,

    bbox_inches="tight"

)

plt.close()


# =====================================
# 17. SAVE FINAL REPORT
# =====================================

print("\n======================================")

print("       EXPLAINABILITY COMPLETED")

print("======================================")


print("Final Prediction:", final_prediction)

print(
    "Final Phishing Probability:",
    round(final_phishing_probability, 2),
    "%"
)

print("Trusted Domain:", trusted)

print("URLhaus Status:", urlhaus_status)

print("\nSHAP Graph Saved Successfully!")

print("Location:", RESULTS_DIR / "url_shap.png")