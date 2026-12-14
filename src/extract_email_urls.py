
import re
from urllib.parse import urlparse

def extract_urls(email_text):

    # Find URLs inside email
    pattern = r'https?://[^\s<>"\']+|www\.[^\s<>"\']+'

    urls = re.findall(
        pattern,
        email_text,
        flags=re.IGNORECASE
    )

    # Remove duplicate URLs
    urls = list(dict.fromkeys(urls))

    return urls


def analyze_email_urls(email_text):

    urls = extract_urls(email_text)

    print("\nEMAIL URL ANALYSIS")
    print("------------------")

    if not urls:
        print("No URLs found in this email.")
        return []

    print("Total URLs found:", len(urls))

    for url in urls:

        print("\nURL:", url)

        check_url = url

        if check_url.lower().startswith("www."):
            check_url = "https://" + check_url

        parsed = urlparse(check_url)

        print("Domain:", parsed.hostname)
        print("Protocol:", parsed.scheme)

    return urls


if __name__ == "__main__":

    test_email = """
    Dear customer,

    Your account has been suspended.

    Please verify your account:
    https://example.com/login

    Thank you.
    """

    analyze_email_urls(test_email)
