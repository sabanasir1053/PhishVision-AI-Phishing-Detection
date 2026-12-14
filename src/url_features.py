
import re
import ipaddress
from urllib.parse import urlparse

import tldextract

SUSPICIOUS_WORDS = [
    "login",
    "verify",
    "account",
    "secure",
    "update",
    "password",
    "banking",
    "confirm"
]


def extract_features(url):

    # Add scheme if missing
    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    parsed = urlparse(url)

    hostname = parsed.hostname or ""

    # Check IP address
    try:
        ipaddress.ip_address(hostname)
        has_ip = 1
    except ValueError:
        has_ip = 0

    # Extract domain information
    extracted = tldextract.extract(hostname)

    subdomain_count = (
        len(extracted.subdomain.split("."))
        if extracted.subdomain else 0
    )

    # Calculate features
    features = {

        "url_length": len(url),

        "hostname_length": len(hostname),

        "dot_count": url.count("."),

        "hyphen_count": url.count("-"),

        "at_count": url.count("@"),

        "https": int(parsed.scheme == "https"),

        "has_ip": has_ip,

        "subdomain_count": subdomain_count,

        "digit_count": sum(
            character.isdigit() for character in url
        ),

        "suspicious_words": sum(
            word in url.lower()
            for word in SUSPICIOUS_WORDS
        ),

        "special_char_count": len(
            re.findall(r"[^a-zA-Z0-9:/._-]", url)
        )
    }

    return features


# Test the function
if __name__ == "__main__":

    test_url = "http://example-login.com"

    result = extract_features(test_url)

    print("\nURL FEATURE EXTRACTION RESULTS")
    print("--------------------------------")

    for feature, value in result.items():

        print(feature, ":", value)
