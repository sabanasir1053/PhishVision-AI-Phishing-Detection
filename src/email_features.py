
import re


def extract_email_features(email_text):

    text = str(email_text).lower()

    suspicious_words = [
        "verify",
        "password",
        "account",
        "urgent",
        "bank",
        "suspended",
        "click here",
        "confirm",
        "login",
        "security"
    ]

    features = {
        "email_length": len(text),

        "word_count": len(text.split()),

        "url_count": len(
            re.findall(r"https?://\S+", text)
        ),

        "exclamation_count": text.count("!"),

        "suspicious_word_count": sum(
            word in text
            for word in suspicious_words
        )
    }

    return features


if __name__ == "__main__":

    sample_email = (
        "Urgent! Verify your account password immediately."
    )

    print(extract_email_features(sample_email))
