from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    session
)

from functools import wraps
from urllib.parse import urlparse
from difflib import SequenceMatcher
from werkzeug.utils import secure_filename

from PIL import Image, UnidentifiedImageError
import pillow_avif

import joblib
import pandas as pd
import re
import os
import ipaddress
import uuid
import sqlite3

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.url_features import extract_features
from src.threat_intelligence import check_urlhaus

from src.database import (
    create_tables,
    save_scan,
    get_all_scans,
    get_dashboard_stats,
    get_chart_data,
    get_daily_stats,
    get_scan_type_stats,
    register_user,
    authenticate_user,
    get_user_profile,
    update_user_profile
)


# =====================================================
# FLASK CONFIGURATION
# =====================================================

app = Flask(__name__)

app.secret_key = os.environ.get(
    "SECRET_KEY",
    "phishvision-development-key-change-this"
)

app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=False,
    SESSION_PERMANENT=False,
    PERMANENT_SESSION_LIFETIME=60 * 60 * 24 * 30
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATABASE = os.path.join(
    BASE_DIR,
    "database",
    "database.db"
)

STATIC_DIR = os.path.join(
    BASE_DIR,
    "static"
)

os.makedirs(STATIC_DIR, exist_ok=True)


# =====================================================
# PROFILE PICTURE CONFIGURATION
# =====================================================

PROFILE_UPLOAD_FOLDER = os.path.join(
    STATIC_DIR,
    "uploads",
    "profile_pictures"
)

os.makedirs(
    PROFILE_UPLOAD_FOLDER,
    exist_ok=True
)

ALLOWED_PROFILE_EXTENSIONS = {
    "png",
    "jpg",
    "jpeg",
    "webp",
    "avif"
}

ALLOWED_IMAGE_FORMATS = {
    "PNG",
    "JPEG",
    "WEBP",
    "AVIF"
}

app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024


def allowed_profile_picture(filename):

    return (
        bool(filename)
        and "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_PROFILE_EXTENSIONS
    )


def validate_profile_picture(file):

    try:

        file.stream.seek(0)

        image = Image.open(file.stream)

        actual_format = image.format

        if actual_format not in ALLOWED_IMAGE_FORMATS:
            return False

        extension = file.filename.rsplit(".", 1)[1].lower()

        expected_formats = {
            "jpg": "JPEG",
            "jpeg": "JPEG",
            "png": "PNG",
            "webp": "WEBP",
            "avif": "AVIF"
        }

        if expected_formats.get(extension) != actual_format:
            return False

        image.verify()

        file.stream.seek(0)

        return True

    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        AttributeError,
        IndexError
    ):

        return False

    finally:

        file.stream.seek(0)


# =====================================================
# DATABASE INITIALIZATION
# =====================================================

create_tables()


# =====================================================
# LOAD MACHINE LEARNING MODELS
# =====================================================

url_model = joblib.load(
    os.path.join(BASE_DIR, "models", "url_model.pkl")
)

url_features = joblib.load(
    os.path.join(BASE_DIR, "models", "url_features.pkl")
)

email_model = joblib.load(
    os.path.join(BASE_DIR, "models", "email_model.pkl")
)

email_vectorizer = joblib.load(
    os.path.join(BASE_DIR, "models", "email_vectorizer.pkl")
)

print("PhishVision ML models loaded successfully!")


# =====================================================
# TRUSTED DOMAINS
# =====================================================

TRUSTED_DOMAINS = {
    "google.com",
    "youtube.com",
    "gmail.com",
    "facebook.com",
    "instagram.com",
    "whatsapp.com",
    "messenger.com",
    "x.com",
    "twitter.com",
    "tiktok.com",
    "snapchat.com",
    "pinterest.com",
    "reddit.com",
    "linkedin.com",
    "discord.com",
    "telegram.org",
    "twitch.tv",
    "microsoft.com",
    "outlook.com",
    "live.com",
    "office.com",
    "apple.com",
    "icloud.com",
    "amazon.com",
    "ebay.com",
    "paypal.com",
    "netflix.com",
    "spotify.com",
    "wikipedia.org",
    "yahoo.com",
    "bing.com",
    "duckduckgo.com",
    "github.com",
    "gitlab.com",
    "stackoverflow.com",
    "zoom.us",
    "dropbox.com",
    "onedrive.live.com",
    "canva.com",
    "adobe.com",
    "openai.com",
    "chatgpt.com",
    "cloudflare.com",
    "wordpress.com",
    "medium.com",
    "booking.com",
    "airbnb.com",
    "daraz.pk",
    "olx.com.pk",
    "easypaisa.com.pk",
    "jazzcash.com.pk",
    "bbc.com",
    "cnn.com"
}

TRUSTED_DOMAINS_FILE = os.path.join(
    BASE_DIR,
    "datasets",
    "trusted_domains.txt"
)

if os.path.isfile(TRUSTED_DOMAINS_FILE):

    with open(
        TRUSTED_DOMAINS_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            domain = line.strip().lower().rstrip(".")

            if domain and not domain.startswith("#"):

                TRUSTED_DOMAINS.add(domain)

print(
    f"Trusted domain entries loaded: {len(TRUSTED_DOMAINS)}"
)


# =====================================================
# CLASS LABEL HELPERS
# =====================================================

def is_phishing_label(label):

    return str(label).strip().lower() in (
        "1",
        "phishing",
        "malicious"
    )


def get_phishing_class(model):

    classes = list(model.classes_)

    for label in classes:

        if is_phishing_label(label):
            return label

    raise ValueError(
        f"Phishing class not found. Model classes: {classes}"
    )


# =====================================================
# RISK LEVEL
# =====================================================

def get_risk_level(probability):

    if probability >= 70:
        return "High"

    elif probability >= 40:
        return "Medium"

    return "Low"


# =====================================================
# URL NORMALIZATION
# =====================================================

def get_hostname(url):

    try:

        url = str(url).strip()

        if not url:
            return None

        if not url.lower().startswith(("http://", "https://")):

            url = "https://" + url

        parsed = urlparse(url)

        hostname = parsed.hostname

        if not hostname:
            return None

        hostname = hostname.lower().rstrip(".")

        hostname = hostname.encode("idna").decode("ascii")

        return hostname

    except (
        ValueError,
        UnicodeError,
        AttributeError
    ):

        return None


def normalize_url(url):

    try:

        url = str(url).strip()

        if not url:
            return None

        if any(character.isspace() for character in url):
            return None

        if not url.lower().startswith(("http://", "https://")):

            if "://" in url:
                return None

            url = "https://" + url

        parsed = urlparse(url)

        if parsed.scheme.lower() not in ("http", "https"):
            return None

        if not parsed.hostname:
            return None

        hostname = parsed.hostname.encode(
            "idna"
        ).decode("ascii")

        if not hostname:
            return None

        if parsed.port is not None:

            if not 1 <= parsed.port <= 65535:
                return None

        if parsed.netloc.endswith(":"):
            return None

        return url

    except (
        ValueError,
        UnicodeError,
        AttributeError
    ):

        return None


# =====================================================
# TRUSTED DOMAIN VERIFICATION
# =====================================================

def is_trusted_domain(url):

    hostname = get_hostname(url)

    if not hostname:
        return False

    hostname = hostname.lower().strip(".")

    for domain in TRUSTED_DOMAINS:

        domain = domain.lower().strip(".")

        if hostname == domain or hostname.endswith("." + domain):

            return True

    return False


# =====================================================
# LOOKALIKE DOMAIN DETECTION
# =====================================================

def check_suspicious_domain(url):

    hostname = get_hostname(url)

    if not hostname:
        return False

    if is_trusted_domain(url):
        return False

    labels = hostname.split(".")

    trusted_brands = {
        domain.split(".")[0].lower()
        for domain in TRUSTED_DOMAINS
    }

    for label in labels:

        tokens = re.split(r"[-_]", label)

        for token in tokens:

            normalized_token = (
                token.lower()
                .replace("0", "o")
                .replace("1", "l")
                .replace("3", "e")
                .replace("5", "s")
                .replace("7", "t")
            )

            for brand in trusted_brands:

                if len(brand) < 4:
                    continue

                if len(normalized_token) < 4:
                    continue

                if normalized_token == brand:
                    return True

                similarity = SequenceMatcher(
                    None,
                    normalized_token,
                    brand
                ).ratio()

                if similarity >= 0.82:
                    return True

    return False


# =====================================================
# DOMAIN CLASSIFICATION
# =====================================================

def classify_url_domain(url):

    hostname = get_hostname(url)

    if not hostname:

        return {
            "prediction": "Suspicious",
            "trusted_domain": False,
            "reason": "Invalid or unrecognized URL."
        }

    try:

        ipaddress.ip_address(hostname)

        return {
            "prediction": "Suspicious",
            "trusted_domain": False,
            "reason": "The URL uses an IP address instead of a recognizable domain name."
        }

    except ValueError:
        pass

    if check_suspicious_domain(url):

        return {
            "prediction": "Suspicious",
            "trusted_domain": False,
            "reason": "The domain resembles a trusted brand and may be a lookalike website."
        }

    if is_trusted_domain(url):

        return {
            "prediction": "Legitimate",
            "trusted_domain": True,
            "reason": "The domain matches an exact entry or genuine subdomain of the trusted-domain allowlist."
        }

    return {
        "prediction": "Suspicious",
        "trusted_domain": False,
        "reason": "The domain is not present in the trusted-domain allowlist."
    }


# =====================================================
# LOGIN REQUIRED DECORATOR
# =====================================================

def login_required(function):

    @wraps(function)
    def wrapper(*args, **kwargs):

        if "user_id" not in session:

            flash(
                "Please login to continue.",
                "warning"
            )

            return redirect(url_for("login"))

        return function(*args, **kwargs)

    return wrapper


# =====================================================
# URL DETECTION EXPLANATION
# =====================================================

def generate_url_explanation(
    url,
    features,
    prediction,
    probability,
    domain_result,
    trusted_domain=False,
    ml_warning=False
):

    hostname = get_hostname(url)

    reasons = []

    if prediction == "Phishing":

        reasons.append(
            f"The Random Forest model detected a phishing probability of {probability:.2f}%."
        )

        if features.get("has_ip", 0):

            reasons.append(
                "The URL uses an IP address instead of a normal domain name."
            )

        if features.get("suspicious_words", 0):

            reasons.append(
                "Suspicious keywords associated with phishing were detected."
            )

        if features.get("subdomain_count", 0) >= 3:

            reasons.append(
                "Multiple subdomains were detected."
            )

        if features.get("at_count", 0) > 0:

            reasons.append(
                "The URL contains an @ symbol that may disguise the actual destination."
            )

        if features.get("https", 0) == 0:

            reasons.append(
                "The URL does not use HTTPS."
            )

        if check_suspicious_domain(url):

            reasons.append(
                "The domain resembles a trusted brand and may be impersonating a legitimate website."
            )

        if len(reasons) == 1:

            reasons.append(
                "The machine learning model identified URL patterns associated with phishing."
            )

    elif prediction == "Legitimate":

        reasons.append(
            f"The domain '{hostname}' matches the configured trusted-domain allowlist."
        )

        reasons.append(
            "The domain passed the configured domain verification check."
        )

        if ml_warning:

            reasons.append(
                f"Warning: The Random Forest model assigned a high phishing probability of {probability:.2f}%, which conflicts with the trusted-domain verification result."
            )

        else:

            reasons.append(
                f"The Random Forest model assigned a phishing probability of {probability:.2f}%."
            )

        reasons.append(
            "Trusted-domain verification checks the hostname only. It does not guarantee that every page, link, or resource is safe."
        )

    else:

        reasons.append(
            f"The URL received a phishing probability of {probability:.2f}%."
        )

        reasons.append(
            domain_result.get(
                "reason",
                "The domain could not be verified."
            )
        )

        if features.get("has_ip", 0):

            reasons.append(
                "The URL uses an IP address instead of a recognizable domain."
            )

        if features.get("suspicious_words", 0):

            reasons.append(
                "Potentially suspicious keywords were detected."
            )

        if features.get("subdomain_count", 0) >= 3:

            reasons.append(
                "The URL contains multiple subdomains."
            )

        if features.get("at_count", 0) > 0:

            reasons.append(
                "An @ symbol was detected in the URL."
            )

        if features.get("https", 0) == 0:

            reasons.append(
                "The URL does not use HTTPS."
            )

    return "\n".join(
        f"• {reason}"
        for reason in dict.fromkeys(reasons)
    )


# =====================================================
# URL PREDICTION
# =====================================================

def predict_url(url, include_shap=False):

    features = extract_features(url)

    X = pd.DataFrame(
        [features],
        columns=url_features
    )

    model_prediction = url_model.predict(X)[0]

    phishing_class = get_phishing_class(url_model)

    classes = list(url_model.classes_)

    phishing_index = classes.index(phishing_class)

    probabilities = url_model.predict_proba(X)[0]

    raw_ml_probability = round(
        float(probabilities[phishing_index]) * 100,
        2
    )

    domain_result = classify_url_domain(url)

    domain_prediction = domain_result["prediction"]

    trusted_domain = domain_result["trusted_domain"]

    # Detect disagreement between ML and trusted-domain verification.
    ml_warning = bool(
        trusted_domain and raw_ml_probability >= 70
    )

    # -------------------------------------------------
    # FINAL CLASSIFICATION
    # -------------------------------------------------

    # A trusted hostname is not automatically considered
    # safe forever. URLhaus confirmed malicious results
    # will override this decision later.
    #
    # ML probability is preserved so disagreement remains
    # visible in the Detection Report.

    if trusted_domain:

        prediction = "Legitimate"

        probability = raw_ml_probability

        decision_source = (
            "Trusted Domain Verification"
        )

    elif raw_ml_probability >= 70:

        prediction = "Phishing"

        probability = raw_ml_probability

        decision_source = (
            "Random Forest Machine Learning"
        )

    elif raw_ml_probability >= 40:

        prediction = "Suspicious"

        probability = raw_ml_probability

        decision_source = (
            "Machine Learning + Domain Verification"
        )

    else:

        prediction = "Suspicious"

        probability = raw_ml_probability

        decision_source = (
            "Domain Verification"
        )

    if prediction == "Phishing":

        risk_level = "High"

    elif prediction == "Suspicious":

        risk_level = "Medium"

    else:

        risk_level = "Low"

    reason = generate_url_explanation(
        url=url,
        features=features,
        prediction=prediction,
        probability=raw_ml_probability,
        domain_result=domain_result,
        trusted_domain=trusted_domain,
        ml_warning=ml_warning
    )

    return {

        "prediction": prediction,

        "probability": probability,

        "ml_probability": raw_ml_probability,

        "raw_ml_probability": raw_ml_probability,

        "risk_level": risk_level,

        "reason": reason,

        "model_prediction": str(model_prediction),

        "domain_prediction": domain_prediction,

        "trusted_domain": trusted_domain,

        "domain_reason": domain_result["reason"],

        "decision_source": decision_source,

        "ml_warning": ml_warning,

        "threat_detected": False,

        "url_features": features

    }


# =====================================================
# EMAIL EXPLANATION
# =====================================================

def generate_email_explanation(
    prediction,
    probability,
    embedded_urls=None
):

    reasons = []

    embedded_urls = embedded_urls or []

    if prediction == "Phishing":

        reasons.append(
            f"The email analysis identified phishing-related patterns. Email phishing probability: {probability:.2f}%."
        )

    elif prediction == "Suspicious":

        reasons.append(
            f"The email received a phishing probability of {probability:.2f}% and requires further verification."
        )

    else:

        reasons.append(
            f"The email machine learning model assigned a phishing probability of {probability:.2f}%."
        )

        reasons.append(
            "The model did not identify strong phishing patterns in the email content."
        )

    phishing_urls = [
        item for item in embedded_urls
        if item.get("prediction") == "Phishing"
    ]

    suspicious_urls = [
        item for item in embedded_urls
        if item.get("prediction") == "Suspicious"
    ]

    legitimate_urls = [
        item for item in embedded_urls
        if item.get("prediction") == "Legitimate"
    ]

    if phishing_urls:

        reasons.append(
            f"{len(phishing_urls)} embedded URL(s) were classified as Phishing."
        )

    if suspicious_urls:

        reasons.append(
            f"{len(suspicious_urls)} embedded URL(s) were classified as Suspicious."
        )

    if legitimate_urls:

        reasons.append(
            f"{len(legitimate_urls)} embedded URL(s) passed the configured trusted-domain verification."
        )

    if not embedded_urls:

        reasons.append(
            "No valid HTTP or HTTPS links were extracted from the email content."
        )

    return "\n".join(
        f"• {reason}"
        for reason in dict.fromkeys(reasons)
    )


# =====================================================
# EMAIL PREDICTION
# =====================================================

def predict_email(email):

    X = email_vectorizer.transform([email])

    model_prediction = email_model.predict(X)[0]

    phishing_class = get_phishing_class(email_model)

    classes = list(email_model.classes_)

    phishing_index = classes.index(phishing_class)

    probabilities = email_model.predict_proba(X)[0]

    probability = round(
        float(probabilities[phishing_index]) * 100,
        2
    )

    if probability >= 70:

        prediction = "Phishing"

    elif probability >= 40:

        prediction = "Suspicious"

    else:

        prediction = "Legitimate"

    return {

        "prediction": prediction,

        "probability": probability,

        "risk_level": get_risk_level(probability),

        "model_prediction": str(model_prediction),

        "decision_source": "Email Machine Learning Model",

        "reason": generate_email_explanation(
            prediction,
            probability
        )

    }


# =====================================================
# EXTRACT URLS FROM EMAIL
# =====================================================

def extract_urls(text):

    pattern = r'https?://[^\s<>"\']+|www\.[^\s<>"\']+'

    urls = re.findall(
        pattern,
        text,
        re.IGNORECASE
    )

    cleaned_urls = []

    for url in urls:

        url = url.rstrip(".,;:!?)]}")

        if url and url not in cleaned_urls:

            cleaned_urls.append(url)

    return cleaned_urls


# =====================================================
# URLHAUS RESULT CHECK
# =====================================================

def is_confirmed_malicious(threat_result):

    if not isinstance(threat_result, dict):
        return False

    status = str(
        threat_result.get("status", "")
    ).strip().lower()

    return status in (
        "malicious",
        "listed",
        "found"
    )


# =====================================================
# APPLY THREAT INTELLIGENCE
# =====================================================

def apply_threat_intelligence(result, threat_result):

    result["threat_detected"] = False

    result["threat_status"] = "NOT_FOUND"

    result["threat_source"] = "UNKNOWN"

    result["threat_category"] = "Unknown"

    result["threat_name"] = "Unknown"

    result["threat_url"] = None

    result["threat_message"] = (
        "No confirmed malicious URL was returned by the threat-intelligence lookup. This does not guarantee that the URL is safe."
    )

    if isinstance(threat_result, dict):

        result["threat_status"] = threat_result.get(
            "status",
            "UNKNOWN"
        )

        result["threat_source"] = threat_result.get(
            "source",
            "UNKNOWN"
        )

        result["threat_category"] = threat_result.get(
            "threat",
            "Unknown"
        )

        result["threat_name"] = threat_result.get(
            "threat",
            "Unknown"
        )

        result["threat_url"] = threat_result.get(
            "url",
            threat_result.get("reference")
        )

        result["threat_message"] = threat_result.get(
            "message",
            "No additional threat-intelligence information available."
        )

    if is_confirmed_malicious(threat_result):

        result["prediction"] = "Phishing"

        result["probability"] = 100.0

        result["risk_level"] = "High"

        result["reason"] = (
            "• URLhaus threat intelligence identified this URL as a known malicious URL.\n"
            "• The URL is present in the threat-intelligence database or was confirmed by the online lookup.\n"
            "• This URL is classified as Phishing with High Risk."
        )

        result["decision_source"] = (
            "URLhaus Threat Intelligence"
        )

        result["threat_detected"] = True

    return result


# =====================================================
# HOMEPAGE ANALYTICS
# =====================================================

@app.route("/")
def home():

    conn = sqlite3.connect(DATABASE)

    conn.row_factory = sqlite3.Row

    try:

        cursor = conn.cursor()

        cursor.execute("""
            SELECT

                COUNT(*) AS total_scans,

                SUM(
                    CASE
                        WHEN LOWER(scan_type) = 'url'
                        THEN 1
                        ELSE 0
                    END
                ) AS total_url_scans,

                SUM(
                    CASE
                        WHEN LOWER(scan_type) = 'email'
                        THEN 1
                        ELSE 0
                    END
                ) AS total_email_scans,

                SUM(
                    CASE
                        WHEN LOWER(prediction) IN ('phishing', 'suspicious')
                        THEN 1
                        ELSE 0
                    END
                ) AS total_threats,

                SUM(
                    CASE
                        WHEN LOWER(prediction) = 'legitimate'
                        THEN 1
                        ELSE 0
                    END
                ) AS total_safe

            FROM scan_history
        """)

        stats = cursor.fetchone()

        return render_template(
            "index.html",
            total_url_scans=stats["total_url_scans"] or 0,
            total_email_scans=stats["total_email_scans"] or 0,
            total_threats=stats["total_threats"] or 0,
            total_safe=stats["total_safe"] or 0
        )

    finally:

        conn.close()


# =====================================================
# HOMEPAGE ENDPOINT ALIAS
# =====================================================

app.add_url_rule(
    "/",
    endpoint="index",
    view_func=home
)


# =====================================================
# USER REGISTRATION
# =====================================================

@app.route("/register", methods=["GET", "POST"])
def register():

    if "user_id" in session:
        return redirect(url_for("dashboard"))

    if request.method == "POST":

        full_name = request.form.get(
            "full_name",
            ""
        ).strip()

        email = request.form.get(
            "email",
            ""
        ).strip().lower()

        password = request.form.get("password", "")

        confirm_password = request.form.get(
            "confirm_password",
            ""
        )

        terms = request.form.get("terms")

        if (
            not full_name
            or not email
            or not password
            or not confirm_password
        ):

            flash(
                "Please fill in all required fields.",
                "danger"
            )

            return redirect(url_for("register"))

        if len(full_name) > 100:

            flash(
                "Full name must not exceed 100 characters.",
                "danger"
            )

            return redirect(url_for("register"))

        email_pattern = r'^[^@\s]+@[^@\s]+\.[^@\s]+$'

        if not re.match(email_pattern, email):

            flash(
                "Please enter a valid email address.",
                "danger"
            )

            return redirect(url_for("register"))

        if len(email) > 150:

            flash(
                "Email address is too long.",
                "danger"
            )

            return redirect(url_for("register"))

        if len(password) < 8:

            flash(
                "Password must contain at least 8 characters.",
                "danger"
            )

            return redirect(url_for("register"))

        if password != confirm_password:

            flash(
                "Passwords do not match.",
                "danger"
            )

            return redirect(url_for("register"))

        if terms != "1":

            flash(
                "Please accept the Terms & Conditions.",
                "danger"
            )

            return redirect(url_for("register"))

        success, message = register_user(
            full_name,
            email,
            password
        )

        if success:

            flash(
                "Registration successful! Please login.",
                "success"
            )

            return redirect(url_for("login"))

        flash(message, "danger")

        return redirect(url_for("register"))

    return render_template("register.html")


# =====================================================
# USER LOGIN
# =====================================================

@app.route("/login", methods=["GET", "POST"])
def login():

    if "user_id" in session:
        return redirect(url_for("dashboard"))

    if request.method == "POST":

        email = request.form.get(
            "email",
            ""
        ).strip().lower()

        password = request.form.get("password", "")

        remember = request.form.get("remember") == "1"

        if not email or not password:

            flash(
                "Please enter your email and password.",
                "danger"
            )

            return redirect(url_for("login"))

        user = authenticate_user(
            email,
            password
        )

        if user:

            session.clear()

            session.permanent = remember

            session["user_id"] = user["id"]

            session["full_name"] = user["full_name"]

            session["email"] = user["email"]

            profile = get_user_profile(user["id"])

            session["profile_picture"] = (
                profile["profile_picture"]
                if profile and profile["profile_picture"]
                else None
            )

            flash(
                "Login successful!",
                "success"
            )

            return redirect(url_for("dashboard"))

        flash(
            "Invalid email or password.",
            "danger"
        )

        return redirect(url_for("login"))

    return render_template("login.html")


# =====================================================
# USER LOGOUT
# =====================================================

@app.route("/logout")
@login_required
def logout():

    session.clear()

    flash(
        "You have been logged out successfully.",
        "success"
    )

    return redirect(url_for("home"))


# =====================================================
# SCANNING PAGE
# =====================================================

@app.route("/scanning")
@login_required
def scanning():

    return render_template("scanning.html")


# =====================================================
# URL AND EMAIL SCANNING
# =====================================================

@app.route("/scan", methods=["POST"])
@login_required
def scan():

    scan_type = request.form.get("scan_type")

    user_input = request.form.get(
        "user_input",
        ""
    ).strip()

    if not user_input:

        flash(
            "Please enter a URL or email content.",
            "danger"
        )

        return redirect(url_for("scanning"))

    try:

        # =============================================
        # URL SCANNING
        # =============================================

        if scan_type == "url":

            normalized_url = normalize_url(user_input)

            if not normalized_url:

                flash(
                    "Please enter a valid HTTP or HTTPS URL.",
                    "danger"
                )

                return redirect(url_for("scanning"))

            result = predict_url(
                normalized_url
            )

            threat_result = check_urlhaus(
                normalized_url
            )

            result = apply_threat_intelligence(
                result,
                threat_result
            )

            result["url"] = normalized_url

            result["normalized_url"] = normalized_url

            result["scan_type"] = "URL"

            save_scan(
                session["user_id"],
                "URL",
                normalized_url,
                result["prediction"],
                result["probability"],
                result["risk_level"]
            )

            return render_template(
                "result.html",
                result=result,
                scan_type="URL",
                threat_result=threat_result,
                extracted_urls=[],
                embedded_urls=[]
            )

        # =============================================
        # EMAIL SCANNING
        # =============================================

        elif scan_type == "email":

            result = predict_email(user_input)

            urls = extract_urls(user_input)

            url_results = []

            for url in urls:

                normalized_url = normalize_url(url)

                if not normalized_url:
                    continue

                # -------------------------------------
                # MACHINE LEARNING + DOMAIN VERIFICATION
                # -------------------------------------

                url_result = predict_url(
                    normalized_url
                )

                # -------------------------------------
                # URLHAUS THREAT INTELLIGENCE
                # -------------------------------------

                embedded_threat = check_urlhaus(
                    normalized_url
                )

                url_result = apply_threat_intelligence(
                    url_result,
                    embedded_threat
                )

                # -------------------------------------
                # STORE FULL EMBEDDED URL ANALYSIS
                # -------------------------------------

                url_results.append({

                    "url": normalized_url,

                    "prediction": url_result["prediction"],

                    "final_prediction": url_result["prediction"],

                    "model_prediction": url_result["model_prediction"],

                    "domain_prediction": url_result["domain_prediction"],

                    "trusted_domain": url_result["trusted_domain"],

                    "domain_reason": url_result["domain_reason"],

                    "probability": url_result["probability"],

                    "ml_probability": url_result["ml_probability"],

                    "risk_level": url_result["risk_level"],

                    "reason": url_result["reason"],

                    "decision_source": url_result["decision_source"],

                    "ml_warning": url_result.get("ml_warning", False),

                    "threat_detected": url_result["threat_detected"],

                    "threat_status": url_result["threat_status"],

                    "threat_source": url_result["threat_source"],

                    "threat_category": url_result["threat_category"],

                    "threat_name": url_result["threat_name"],

                    "threat_url": url_result["threat_url"],

                    "threat_message": url_result["threat_message"]

                })

            # -----------------------------------------
            # OVERALL EMAIL CLASSIFICATION
            # -----------------------------------------

            phishing_urls = [
                item for item in url_results
                if item["prediction"] == "Phishing"
            ]

            suspicious_urls = [
                item for item in url_results
                if item["prediction"] == "Suspicious"
            ]

            if phishing_urls:

                result["prediction"] = "Phishing"

                result["risk_level"] = "High"

                if any(
                    item["threat_detected"]
                    for item in phishing_urls
                ):

                    result["probability"] = 100.0

                else:

                    highest_url_probability = max(
                        item["probability"]
                        for item in phishing_urls
                    )

                    result["probability"] = max(
                        result["probability"],
                        highest_url_probability
                    )

                result["decision_source"] = (
                    "Email Analysis + Embedded URL Detection"
                )

            elif suspicious_urls:

                if result["prediction"] == "Legitimate":

                    result["prediction"] = "Suspicious"

                if result["prediction"] == "Suspicious":

                    result["risk_level"] = "Medium"

                result["decision_source"] = (
                    "Email Analysis + Domain Verification"
                )

            # -----------------------------------------
            # FINAL EMAIL EXPLANATION
            # -----------------------------------------

            result["reason"] = generate_email_explanation(
                result["prediction"],
                result["probability"],
                url_results
            )

            # -----------------------------------------
            # RESULT INFORMATION
            # -----------------------------------------

            result["embedded_urls"] = url_results

            result["email"] = user_input

            result["scan_type"] = "Email"

            # -----------------------------------------
            # SAVE EMAIL SCAN
            # -----------------------------------------

            save_scan(
                session["user_id"],
                "Email",
                user_input,
                result["prediction"],
                result["probability"],
                result["risk_level"]
            )

            return render_template(
                "result.html",
                result=result,
                scan_type="Email",
                threat_result=None,
                extracted_urls=url_results,
                embedded_urls=url_results
            )

        else:

            flash(
                "Invalid scan type.",
                "danger"
            )

            return redirect(url_for("scanning"))

    except Exception as e:

        import traceback

        print("\n========== PHISHVISION SCAN ERROR ==========")

        print("Error Type:", type(e).__name__)

        print("Error Message:", str(e))

        traceback.print_exc()

        print("============================================\n")

        app.logger.exception("Scan failed")

        flash(
            f"Scanning failed: {type(e).__name__}: {str(e)}",
            "danger"
        )

        return redirect(url_for("scanning"))


# =====================================================
# SCAN HISTORY
# =====================================================

@app.route("/history")
@login_required
def history():

    scans = get_all_scans(
        session["user_id"]
    )

    return render_template(
        "history.html",
        scans=scans
    )


# =====================================================
# SCANNING ANALYTICS
# =====================================================

@app.route("/analytics")
@login_required
def analytics():

    user_id = session["user_id"]

    stats = get_dashboard_stats(user_id)

    chart_data = get_chart_data(user_id)

    daily_data = get_daily_stats(user_id)

    scan_type_data = get_scan_type_stats(user_id)

    total = stats["total_scans"]

    phishing_percentage = (
        round(
            (stats["phishing_scans"] / total) * 100,
            2
        )
        if total > 0 else 0
    )

    return render_template(
        "analytics.html",
        stats=stats,
        chart_data=chart_data,
        daily_data=daily_data,
        scan_type_data=scan_type_data,
        phishing_percentage=phishing_percentage
    )


# =====================================================
# USER DASHBOARD
# =====================================================

@app.route("/dashboard")
@login_required
def dashboard():

    user_id = session["user_id"]

    user = get_user_profile(user_id)

    if not user:

        session.clear()

        flash(
            "User account not found. Please login again.",
            "danger"
        )

        return redirect(url_for("login"))

    session["full_name"] = user["full_name"]

    session["email"] = user["email"]

    session["profile_picture"] = (
        user["profile_picture"]
        if user["profile_picture"]
        else None
    )

    stats = get_dashboard_stats(user_id)

    chart_data = get_chart_data(user_id)

    daily_data = get_daily_stats(user_id)

    scan_type_data = get_scan_type_stats(user_id)

    total = stats["total_scans"]

    phishing_percentage = (
        round(
            (stats["phishing_scans"] / total) * 100,
            2
        )
        if total > 0 else 0
    )

    # DAILY SCAN CHART

    days = [
        row["date"]
        for row in daily_data
    ]

    daily_values = [
        row["total"]
        for row in daily_data
    ]

    plt.figure(figsize=(10, 5))

    if days:

        plt.plot(
            days,
            daily_values,
            marker="o",
            label="Total Scans"
        )

        plt.legend()

    else:

        plt.text(
            0.5,
            0.5,
            "No scan data available",
            ha="center",
            va="center"
        )

    plt.xlabel("Date")

    plt.ylabel("Number of Scans")

    plt.title("Daily Scan Statistics")

    plt.xticks(rotation=45)

    plt.tight_layout()

    plt.savefig(
        os.path.join(STATIC_DIR, "daily_stats.png"),
        dpi=120
    )

    plt.close()

    # URL VS EMAIL CHART

    scan_labels = [
        row["scan_type"]
        for row in scan_type_data
    ]

    scan_values = [
        row["total"]
        for row in scan_type_data
    ]

    plt.figure(figsize=(7, 5))

    if scan_values:

        plt.bar(
            scan_labels,
            scan_values
        )

    else:

        plt.text(
            0.5,
            0.5,
            "No scan data available",
            ha="center",
            va="center"
        )

    plt.title("URL vs Email Scans")

    plt.ylabel("Total Scans")

    plt.tight_layout()

    plt.savefig(
        os.path.join(STATIC_DIR, "scan_comparison.png"),
        dpi=120
    )

    plt.close()

    # PHISHING DISTRIBUTION CHART

    chart_counts = {
        row["prediction"]: row["total"]
        for row in chart_data
    }

    labels = [
        "Phishing",
        "Suspicious",
        "Legitimate"
    ]

    values = [
        chart_counts.get("Phishing", 0),
        chart_counts.get("Suspicious", 0),
        chart_counts.get("Legitimate", 0)
    ]

    plt.figure(figsize=(7, 5))

    if sum(values) > 0:

        plt.pie(
            values,
            labels=labels,
            autopct="%1.1f%%",
            startangle=90
        )

    else:

        plt.text(
            0.5,
            0.5,
            "No scan data available",
            ha="center",
            va="center"
        )

    plt.title("Phishing Detection Distribution")

    plt.tight_layout()

    plt.savefig(
        os.path.join(STATIC_DIR, "dashboard_chart.png"),
        dpi=120
    )

    plt.close()

    return render_template(
        "dashboard.html",
        stats=stats,
        phishing_percentage=phishing_percentage,
        chart_data=chart_data,
        daily_data=daily_data,
        scan_type_data=scan_type_data,
        user=user
    )


# =====================================================
# EDITABLE USER PROFILE
# =====================================================

@app.route("/profile", methods=["GET", "POST"])
@login_required
def profile():

    user_id = session["user_id"]

    if request.method == "POST":

        full_name = request.form.get(
            "full_name",
            ""
        ).strip()

        email = request.form.get(
            "email",
            ""
        ).strip().lower()

        new_password = request.form.get(
            "new_password",
            ""
        )

        confirm_password = request.form.get(
            "confirm_password",
            ""
        )

        profile_file = request.files.get("profile_picture")

        # NAME AND EMAIL VALIDATION

        if not full_name or not email:

            flash(
                "Name and email are required.",
                "danger"
            )

            return redirect(url_for("profile"))

        if len(full_name) > 100:

            flash(
                "Name must not exceed 100 characters.",
                "danger"
            )

            return redirect(url_for("profile"))

        email_pattern = r'^[^@\s]+@[^@\s]+\.[^@\s]+$'

        if not re.match(email_pattern, email):

            flash(
                "Please enter a valid email address.",
                "danger"
            )

            return redirect(url_for("profile"))

        if len(email) > 150:

            flash(
                "Email address is too long.",
                "danger"
            )

            return redirect(url_for("profile"))

        # PASSWORD VALIDATION

        if new_password:

            if len(new_password) < 8:

                flash(
                    "Password must contain at least 8 characters.",
                    "danger"
                )

                return redirect(url_for("profile"))

            if new_password != confirm_password:

                flash(
                    "Passwords do not match.",
                    "danger"
                )

                return redirect(url_for("profile"))

        elif confirm_password:

            flash(
                "Enter a new password first.",
                "danger"
            )

            return redirect(url_for("profile"))

        # PROFILE PICTURE VALIDATION

        picture_path = None

        save_path = None

        if profile_file and profile_file.filename:

            if not allowed_profile_picture(profile_file.filename):

                flash(
                    "Only PNG, JPG, JPEG, WEBP and AVIF images are allowed.",
                    "danger"
                )

                return redirect(url_for("profile"))

            if not validate_profile_picture(profile_file):

                flash(
                    "Invalid image file. Please upload a valid image.",
                    "danger"
                )

                return redirect(url_for("profile"))

            extension = profile_file.filename.rsplit(
                ".",
                1
            )[1].lower()

            filename = secure_filename(
                f"{uuid.uuid4().hex}.{extension}"
            )

            save_path = os.path.join(
                PROFILE_UPLOAD_FOLDER,
                filename
            )

            try:

                profile_file.save(save_path)

                picture_path = (
                    f"uploads/profile_pictures/{filename}"
                )

            except OSError:

                app.logger.exception(
                    "Profile picture upload failed"
                )

                flash(
                    "Could not upload profile picture.",
                    "danger"
                )

                return redirect(url_for("profile"))

        # UPDATE DATABASE

        try:

            success, message = update_user_profile(
                user_id=user_id,
                full_name=full_name,
                email=email,
                new_password=new_password or None,
                profile_picture=picture_path
            )

        except Exception:

            app.logger.exception(
                "Profile update failed"
            )

            success = False

            message = (
                "An error occurred while updating your profile."
            )

        # UPDATE SESSION

        if success:

            updated_user = get_user_profile(user_id)

            if updated_user:

                session["full_name"] = updated_user["full_name"]

                session["email"] = updated_user["email"]

                session["profile_picture"] = (
                    updated_user["profile_picture"]
                    if updated_user["profile_picture"]
                    else None
                )

            flash(
                "Profile updated successfully!",
                "success"
            )

            return redirect(url_for("profile"))

        # REMOVE UNUSED UPLOADED IMAGE

        if save_path and os.path.exists(save_path):

            try:

                os.remove(save_path)

            except OSError:

                app.logger.exception(
                    "Could not remove unused profile picture"
                )

        flash(
            message,
            "danger"
        )

        return redirect(url_for("profile"))

    # DISPLAY PROFILE

    user = get_user_profile(user_id)

    if not user:

        session.clear()

        flash(
            "User account not found. Please login again.",
            "danger"
        )

        return redirect(url_for("login"))

    session["full_name"] = user["full_name"]

    session["email"] = user["email"]

    session["profile_picture"] = (
        user["profile_picture"]
        if user["profile_picture"]
        else None
    )

    return render_template(
        "profile.html",
        user=user
    )


# =====================================================
# FILE UPLOAD ERROR HANDLER
# =====================================================

@app.errorhandler(413)
def file_too_large(error):

    flash(
        "Profile picture must not exceed 5 MB.",
        "danger"
    )

    return redirect(url_for("profile"))


# =====================================================
# 404 ERROR HANDLER
# =====================================================

@app.errorhandler(404)
def page_not_found(error):

    return render_template("index.html"), 404


# =====================================================
# START FLASK APPLICATION
# =====================================================

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )