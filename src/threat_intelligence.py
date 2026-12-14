import os
import csv
import time
import requests

from pathlib import Path
from datetime import datetime, timedelta, timezone
from urllib.parse import urlparse


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "datasets"

URLHAUS_DATABASE = DATASET_DIR / "urlhaus_database.csv"

API_URL = "https://urlhaus-api.abuse.ch/v1/url/"

DOWNLOAD_URL = "https://urlhaus-api.abuse.ch/v2/files/exports/{}/recent.csv"

REQUEST_TIMEOUT = 15

UPDATE_INTERVAL = 10


# ==========================================
# LOAD ENVIRONMENT VARIABLES
# ==========================================

try:
    from dotenv import load_dotenv

    load_dotenv(BASE_DIR / ".env")

except ImportError:
    pass


def get_api_key():

    return os.getenv("URLHAUS_API_KEY", "").strip()


# ==========================================
# URL VALIDATION
# ==========================================

def validate_url(url):

    try:

        parsed = urlparse(url)

        return (
            parsed.scheme in ("http", "https")
            and bool(parsed.hostname)
        )

    except (ValueError, AttributeError):

        return False


# ==========================================
# URLHAUS CSV READER
# ==========================================

def get_urlhaus_csv_reader(file):

    lines = (
        line for line in file
        if line.strip() and not (
            line.lstrip().startswith("#")
            and not line.lstrip().startswith("# id,")
        )
    )

    reader = csv.DictReader(lines)

    if reader.fieldnames:

        reader.fieldnames = [
            name.lstrip("# ").strip()
            for name in reader.fieldnames
        ]

    return reader


# ==========================================
# OFFLINE DATABASE CHECK
# ==========================================

def check_offline_database(url):

    if not URLHAUS_DATABASE.exists():

        return {
            "status": "DATABASE_UNAVAILABLE",
            "message": "Offline URLhaus database not found."
        }

    try:

        with open(
            URLHAUS_DATABASE,
            "r",
            encoding="utf-8-sig",
            errors="replace",
            newline=""
        ) as file:

            reader = get_urlhaus_csv_reader(file)

            if (
                not reader.fieldnames
                or "url" not in reader.fieldnames
            ):

                return {
                    "status": "DATABASE_ERROR",
                    "message": "Invalid URLhaus CSV database format."
                }

            for row in reader:

                database_url = (
                    row.get("url") or ""
                ).strip()

                if database_url == url.strip():

                    return {
                        "status": "FOUND",
                        "source": "OFFLINE_DATABASE",
                        "message": "URL found in offline URLhaus database.",
                        "url_status": row.get("url_status", ""),
                        "threat": row.get("threat", ""),
                        "tags": row.get("tags", ""),
                        "date_added": row.get("dateadded", ""),
                        "urlhaus_link": row.get("urlhaus_link", "")
                    }

        return {
            "status": "NOT_FOUND",
            "source": "OFFLINE_DATABASE",
            "message": "URL not found in offline URLhaus database."
        }

    except (OSError, csv.Error) as error:

        return {
            "status": "DATABASE_ERROR",
            "message": str(error)
        }


# ==========================================
# UPDATE OFFLINE DATABASE
# ==========================================

def update_urlhaus_database(force=False):

    api_key = get_api_key()

    if not api_key:

        return {
            "status": "SKIPPED",
            "message": "URLhaus API key is unavailable."
        }

    # Check database freshness

    if URLHAUS_DATABASE.exists() and not force:

        modified = datetime.fromtimestamp(
            URLHAUS_DATABASE.stat().st_mtime,
            tz=timezone.utc
        )

        age = datetime.now(timezone.utc) - modified

        if age < timedelta(minutes=UPDATE_INTERVAL):

            return {
                "status": "UP_TO_DATE",
                "message": "Offline URLhaus database is recent."
            }

    DATASET_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_file = URLHAUS_DATABASE.with_suffix(".tmp")

    # Download database with retries

    for attempt in range(3):

        try:

            print(
                f"Downloading URLhaus database... "
                f"Attempt {attempt + 1}/3"
            )

            with requests.get(
                DOWNLOAD_URL.format(api_key),
                timeout=(30, 180),
                stream=True
            ) as response:

                response.raise_for_status()

                downloaded = 0

                with open(temporary_file, "wb") as file:

                    for chunk in response.iter_content(
                        chunk_size=1024 * 1024
                    ):

                        if chunk:

                            file.write(chunk)

                            downloaded += len(chunk)

                if downloaded == 0:

                    raise ValueError(
                        "Downloaded URLhaus database is empty."
                    )

            # Validate downloaded CSV

            with open(
                temporary_file,
                "r",
                encoding="utf-8-sig",
                errors="replace",
                newline=""
            ) as file:

                reader = get_urlhaus_csv_reader(file)

                if (
                    not reader.fieldnames
                    or "url" not in reader.fieldnames
                ):

                    raise ValueError(
                        f"Invalid URLhaus CSV format: "
                        f"{reader.fieldnames}"
                    )

                record_count = sum(
                    1 for _ in reader
                )

            if record_count == 0:

                raise ValueError(
                    "URLhaus database contains no URL records."
                )

            # Replace old database only after successful validation

            os.replace(
                temporary_file,
                URLHAUS_DATABASE
            )

            return {
                "status": "UPDATED",
                "message": "URLhaus database updated successfully.",
                "records": record_count,
                "size_mb": round(
                    downloaded / (1024 * 1024),
                    2
                ),
                "updated_at": datetime.now(
                    timezone.utc
                ).isoformat()
            }

        except requests.exceptions.RequestException as error:

            print("Download error:", error)

            if attempt < 2:

                time.sleep(3)

        except (OSError, csv.Error, ValueError) as error:

            print("Database error:", error)

            break

        finally:

            if temporary_file.exists():

                try:

                    temporary_file.unlink()

                except OSError:

                    pass

    return {
        "status": "UPDATE_ERROR",
        "message": (
            "URLhaus database download failed. "
            "Existing database retained."
        )
    }


# ==========================================
# ONLINE URLHAUS CHECK
# ==========================================

def check_online_urlhaus(url):

    api_key = get_api_key()

    if not api_key:

        return {
            "status": "API_UNAVAILABLE",
            "message": "URLhaus API key is not configured."
        }

    try:

        response = requests.post(
            API_URL,
            headers={
                "Auth-Key": api_key
            },
            data={
                "url": url
            },
            timeout=REQUEST_TIMEOUT
        )

        response.raise_for_status()

        result = response.json()

        query_status = result.get("query_status")

        if query_status == "ok":

            return {
                "status": "FOUND",
                "source": "ONLINE_API",
                "message": "URL found in live URLhaus database.",
                "url_status": result.get("url_status"),
                "threat": result.get("threat"),
                "tags": result.get("tags", []),
                "date_added": result.get("date_added"),
                "urlhaus_link": result.get("urlhaus_reference")
            }

        if query_status == "no_results":

            return {
                "status": "NOT_FOUND",
                "source": "ONLINE_API",
                "message": "URL not found in live URLhaus database."
            }

        return {
            "status": "API_ERROR",
            "message": str(query_status)
        }

    except requests.exceptions.Timeout:

        return {
            "status": "TIMEOUT",
            "message": "URLhaus API request timed out."
        }

    except requests.exceptions.RequestException as error:

        return {
            "status": "CONNECTION_ERROR",
            "message": str(error)
        }

    except ValueError:

        return {
            "status": "INVALID_RESPONSE",
            "message": "Invalid URLhaus API response."
        }


# ==========================================
# HYBRID URLHAUS CHECKER
# ==========================================

def check_urlhaus(url):

    if not isinstance(url, str) or not validate_url(url):

        return {
            "status": "INVALID_URL",
            "message": "Please enter a valid HTTP or HTTPS URL."
        }

    # 1. Check live URLhaus API

    online_result = check_online_urlhaus(url)

    # 2. Live API confirms a match

    if online_result["status"] == "FOUND":

        return online_result

    # 3. Live API says no results.
    # Do not override a live result with an older offline snapshot.

    if online_result["status"] == "NOT_FOUND":

        return online_result

    # 4. API unavailable.
    # Use offline database as fallback.

    offline_result = check_offline_database(url)

    if offline_result["status"] == "FOUND":

        return offline_result

    return {
        "status": offline_result["status"],
        "source": "OFFLINE_DATABASE",
        "message": (
            "Online URLhaus unavailable. "
            + offline_result.get("message", "")
        ),
        "online_status": online_result["status"]
    }


# ==========================================
# TEST PROGRAM
# ==========================================

if __name__ == "__main__":

    print("\nURLHAUS HYBRID THREAT INTELLIGENCE")

    print("==================================")

    print("\nUpdating offline database...")

    update_result = update_urlhaus_database(
        force=True
    )

    print(update_result)

    test_url = "https://example.com"

    print("\nTesting URL:", test_url)

    result = check_urlhaus(test_url)

    for key, value in result.items():

        print(f"{key}: {value}")
        