
import joblib
import pandas as pd
import re

from src.url_features import extract_features

# Load email model
email_model = joblib.load("models/email_model.pkl")
email_vectorizer = joblib.load(
    "models/email_vectorizer.pkl"
)

# Load URL model
url_model = joblib.load("models/url_model.pkl")
url_feature_names = joblib.load(
    "models/url_features.pkl"
)


def extract_urls(email_text):

    pattern = r'https?://[^\s<>"\']+|www\.[^\s<>"\']+'

    return list(dict.fromkeys(
        re.findall(pattern, email_text, re.IGNORECASE)
    ))


def analyze_email(email_text):

    # Email prediction
    email_vector = email_vectorizer.transform(
        [email_text]
    )

    email_probability = email_model.predict_proba(
        email_vector
    )[0]

    email_index = list(
        email_model.classes_
    ).index(1)

    email_risk = float(email_probability[email_index])

    # Extract URLs
    urls = extract_urls(email_text)

    url_results = []

    for url in urls:

        features = extract_features(url)

        X = pd.DataFrame(
            [features],
            columns=url_feature_names
        )

        probability = url_model.predict_proba(X)[0]

        phishing_index = list(
            url_model.classes_
        ).index(1)

        url_risk = float(probability[phishing_index])

        url_results.append({
            "url": url,
            "phishing_probability": round(
                url_risk * 100, 2
            )
        })

    # Combined risk
    risks = [email_risk]

    risks.extend(
        item["phishing_probability"] / 100
        for item in url_results
    )

    combined_risk = max(risks)

    if combined_risk >= 0.60:
        risk_level = "High"
    elif combined_risk >= 0.30:
        risk_level = "Medium"
    else:
        risk_level = "Low"

    return {
        "email_phishing_probability": round(
            email_risk * 100, 2
        ),
        "extracted_urls": url_results,
        "combined_risk": round(
            combined_risk * 100, 2
        ),
        "risk_level": risk_level
    }


if __name__ == "__main__":

    test_email = """
    Your account has been suspended.
    Verify your password immediately:
    https://example.com/login
    """

    result = analyze_email(test_email)

    print("\nCOMBINED PHISHING ANALYSIS")
    print("-------------------------")

    print(
        "Email phishing probability:",
        result["email_phishing_probability"], "%"
    )

    print("\nExtracted URLs:")

    for item in result["extracted_urls"]:
        print(item)

    print("\nCombined risk:", result["combined_risk"], "%")
    print("Risk level:", result["risk_level"])
