
import joblib

# Load trained model
model = joblib.load("models/email_model.pkl")

# Load TF-IDF vectorizer
vectorizer = joblib.load("models/email_vectorizer.pkl")


def predict_email(email_text):

    # Convert email into numerical features
    email_vector = vectorizer.transform([email_text])

    # Predict class
    prediction = model.predict(email_vector)[0]

    # Get phishing probability
    probabilities = model.predict_proba(email_vector)[0]

    phishing_index = list(model.classes_).index(1)

    phishing_probability = probabilities[phishing_index]

    if prediction == 1:
        result = "Phishing"
    else:
        result = "Legitimate"

    return {
        "prediction": result,
        "phishing_probability": round(
            float(phishing_probability) * 100, 2
        )
    }


# Test email
if __name__ == "__main__":

    test_email = """
    Your account has been suspended.
    Click here immediately to verify your password.
    """

    result = predict_email(test_email)

    print("\nEMAIL DETECTION RESULT")
    print("----------------------")

    print("Prediction:", result["prediction"])

    print(
        "Phishing Probability:",
        str(result["phishing_probability"]) + "%"
    )
