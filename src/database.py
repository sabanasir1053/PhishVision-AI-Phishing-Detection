import sqlite3
import os

from werkzeug.security import generate_password_hash, check_password_hash


# ==========================================
# DATABASE CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DB_DIR = os.path.join(BASE_DIR, "database")

os.makedirs(DB_DIR, exist_ok=True)

DB_PATH = os.path.join(DB_DIR, "database.db")


# ==========================================
# DATABASE CONNECTION
# ==========================================

def get_connection():

    connection = sqlite3.connect(DB_PATH, timeout=10)

    connection.row_factory = sqlite3.Row

    return connection


# ==========================================
# CREATE DATABASE TABLES
# ==========================================

def create_tables():

    connection = get_connection()

    try:

        cursor = connection.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL COLLATE NOCASE UNIQUE,
                password TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS scan_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scan_type TEXT NOT NULL,
                user_input TEXT NOT NULL,
                prediction TEXT NOT NULL,
                phishing_probability REAL NOT NULL,
                risk_level TEXT NOT NULL,
                scan_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                user_id INTEGER REFERENCES users(id)
            )
        """)

        # Check users columns

        cursor.execute("PRAGMA table_info(users)")

        user_columns = [
            row["name"] for row in cursor.fetchall()
        ]

        # Add profile picture column if missing

        if "profile_picture" not in user_columns:

            cursor.execute("""
                ALTER TABLE users
                ADD COLUMN profile_picture TEXT
            """)

        # Check scan history columns

        cursor.execute("PRAGMA table_info(scan_history)")

        scan_columns = [
            row["name"] for row in cursor.fetchall()
        ]

        # Add user_id to older databases

        if "user_id" not in scan_columns:

            cursor.execute("""
                ALTER TABLE scan_history
                ADD COLUMN user_id INTEGER REFERENCES users(id)
            """)

        # Indexes

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_scan_user
            ON scan_history(user_id)
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_scan_date
            ON scan_history(scan_date)
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_scan_prediction
            ON scan_history(prediction)
        """)

        connection.commit()

        print("Database initialized successfully!")

    except sqlite3.Error as error:

        connection.rollback()

        print("Database initialization error:", error)

        raise

    finally:

        connection.close()


# ==========================================
# REGISTER USER
# ==========================================

def register_user(full_name, email, password):

    connection = get_connection()

    try:

        cursor = connection.cursor()

        full_name = full_name.strip()
        email = email.strip().lower()

        if not full_name or not email or not password:

            return False, "All fields are required."

        if len(full_name) > 100:

            return False, "Name must not exceed 100 characters."

        if len(email) > 150:

            return False, "Email address is too long."

        cursor.execute("""
            SELECT id
            FROM users
            WHERE email = ?
        """, (email,))

        if cursor.fetchone():

            return False, "Email already registered."

        hashed_password = generate_password_hash(password)

        cursor.execute("""
            INSERT INTO users (
                full_name,
                email,
                password
            )
            VALUES (?, ?, ?)
        """, (
            full_name,
            email,
            hashed_password
        ))

        connection.commit()

        return True, "Registration successful!"

    except sqlite3.IntegrityError:

        connection.rollback()

        return False, "Email already registered."

    except sqlite3.Error as error:

        connection.rollback()

        return False, str(error)

    finally:

        connection.close()


# ==========================================
# AUTHENTICATE USER
# ==========================================

def authenticate_user(email, password):

    connection = get_connection()

    try:

        cursor = connection.cursor()

        email = email.strip().lower()

        cursor.execute("""
            SELECT
                id,
                full_name,
                email,
                password,
                profile_picture,
                created_at
            FROM users
            WHERE email = ?
        """, (email,))

        user = cursor.fetchone()

        if user and check_password_hash(
            user["password"],
            password
        ):

            return {
                "id": user["id"],
                "full_name": user["full_name"],
                "email": user["email"],
                "profile_picture": user["profile_picture"],
                "created_at": user["created_at"]
            }

        return None

    finally:

        connection.close()


# ==========================================
# GET USER PROFILE
# ==========================================

def get_user_profile(user_id):

    connection = get_connection()

    try:

        cursor = connection.cursor()

        cursor.execute("""
            SELECT
                id,
                full_name,
                email,
                profile_picture,
                created_at
            FROM users
            WHERE id = ?
        """, (user_id,))

        user = cursor.fetchone()

        return dict(user) if user else None

    finally:

        connection.close()


# ==========================================
# UPDATE USER PROFILE
# ==========================================

def update_user_profile(
    user_id,
    full_name,
    email,
    new_password=None,
    profile_picture=None
):

    connection = get_connection()

    try:

        cursor = connection.cursor()

        full_name = full_name.strip()
        email = email.strip().lower()

        # Validate required fields

        if not full_name or not email:

            return False, "Name and email are required."

        if len(full_name) > 100:

            return False, "Name must not exceed 100 characters."

        if len(email) > 150:

            return False, "Email address is too long."

        # Validate password before updating anything

        if new_password and len(new_password) < 8:

            return False, "Password must contain at least 8 characters."

        # Check user existence

        cursor.execute("""
            SELECT id
            FROM users
            WHERE id = ?
        """, (user_id,))

        if not cursor.fetchone():

            return False, "User account not found."

        # Check duplicate email

        cursor.execute("""
            SELECT id
            FROM users
            WHERE email = ?
            AND id != ?
        """, (email, user_id))

        if cursor.fetchone():

            return False, "This email is already registered."

        # Update name and email

        cursor.execute("""
            UPDATE users
            SET
                full_name = ?,
                email = ?
            WHERE id = ?
        """, (
            full_name,
            email,
            user_id
        ))

        # Update password if provided

        if new_password:

            hashed_password = generate_password_hash(
                new_password
            )

            cursor.execute("""
                UPDATE users
                SET password = ?
                WHERE id = ?
            """, (
                hashed_password,
                user_id
            ))

        # Update picture only when a new picture is provided

        if profile_picture is not None:

            cursor.execute("""
                UPDATE users
                SET profile_picture = ?
                WHERE id = ?
            """, (
                profile_picture,
                user_id
            ))

        connection.commit()

        return True, "Profile updated successfully!"

    except sqlite3.IntegrityError:

        connection.rollback()

        return False, "This email is already registered."

    except sqlite3.Error as error:

        connection.rollback()

        return False, str(error)

    finally:

        connection.close()


# ==========================================
# SAVE SCAN
# ==========================================

def save_scan(
    user_id,
    scan_type,
    user_input,
    prediction,
    probability,
    risk_level
):

    connection = get_connection()

    try:

        cursor = connection.cursor()

        cursor.execute("""
            INSERT INTO scan_history (
                user_id,
                scan_type,
                user_input,
                prediction,
                phishing_probability,
                risk_level
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            user_id,
            scan_type,
            user_input,
            prediction,
            probability,
            risk_level
        ))

        connection.commit()

        return True

    finally:

        connection.close()


# ==========================================
# GET COMPLETE SCAN HISTORY
# ==========================================

def get_history():

    connection = get_connection()

    try:

        cursor = connection.cursor()

        cursor.execute("""
            SELECT *
            FROM scan_history
            ORDER BY id DESC
        """)

        return cursor.fetchall()

    finally:

        connection.close()


# ==========================================
# GET ALL SCANS
# ==========================================

def get_all_scans(user_id=None):

    connection = get_connection()

    try:

        cursor = connection.cursor()

        if user_id is None:

            cursor.execute("""
                SELECT *
                FROM scan_history
                ORDER BY id DESC
            """)

        else:

            cursor.execute("""
                SELECT *
                FROM scan_history
                WHERE user_id = ?
                ORDER BY id DESC
            """, (user_id,))

        return cursor.fetchall()

    finally:

        connection.close()


# ==========================================
# DASHBOARD STATISTICS
# ==========================================

def get_dashboard_stats(user_id=None):

    connection = get_connection()

    try:

        cursor = connection.cursor()

        query = """
            SELECT

                COUNT(*) AS total_scans,

                SUM(
                    CASE
                        WHEN LOWER(prediction) = 'phishing'
                        THEN 1 ELSE 0
                    END
                ) AS phishing_scans,

                SUM(
                    CASE
                        WHEN LOWER(prediction) IN (
                            'legitimate',
                            'safe',
                            'benign'
                        )
                        THEN 1 ELSE 0
                    END
                ) AS legitimate_scans,

                SUM(
                    CASE
                        WHEN LOWER(prediction) = 'suspicious'
                        THEN 1 ELSE 0
                    END
                ) AS suspicious_scans,

                SUM(
                    CASE
                        WHEN LOWER(scan_type) = 'url'
                        THEN 1 ELSE 0
                    END
                ) AS url_scans,

                SUM(
                    CASE
                        WHEN LOWER(scan_type) = 'email'
                        THEN 1 ELSE 0
                    END
                ) AS email_scans

            FROM scan_history
        """

        if user_id is not None:

            cursor.execute(
                query + " WHERE user_id = ?",
                (user_id,)
            )

        else:

            cursor.execute(query)

        row = cursor.fetchone()

        return {

            "total_scans": row["total_scans"] or 0,

            "phishing_scans": row["phishing_scans"] or 0,

            "legitimate_scans": row["legitimate_scans"] or 0,

            "suspicious_scans": row["suspicious_scans"] or 0,

            "url_scans": row["url_scans"] or 0,

            "email_scans": row["email_scans"] or 0

        }

    finally:

        connection.close()


# ==========================================
# PREDICTION CHART DATA
# ==========================================

def get_chart_data(user_id=None):

    connection = get_connection()

    try:

        cursor = connection.cursor()

        query = """
            SELECT
                prediction,
                COUNT(*) AS total
            FROM scan_history
        """

        if user_id is not None:

            cursor.execute(
                query + """
                    WHERE user_id = ?
                    GROUP BY prediction
                    ORDER BY prediction
                """,
                (user_id,)
            )

        else:

            cursor.execute(
                query + """
                    GROUP BY prediction
                    ORDER BY prediction
                """
            )

        records = cursor.fetchall()

        return [
            {
                "prediction": row["prediction"],
                "total": row["total"]
            }
            for row in records
        ]

    finally:

        connection.close()


# ==========================================
# DAILY STATISTICS
# ==========================================

def get_daily_stats(user_id=None):

    connection = get_connection()

    try:

        cursor = connection.cursor()

        query = """
            SELECT
                DATE(scan_date) AS scan_day,
                COUNT(*) AS total
            FROM scan_history
        """

        if user_id is not None:

            cursor.execute(
                query + """
                    WHERE user_id = ?
                    GROUP BY DATE(scan_date)
                    ORDER BY scan_day
                """,
                (user_id,)
            )

        else:

            cursor.execute(
                query + """
                    GROUP BY DATE(scan_date)
                    ORDER BY scan_day
                """
            )

        records = cursor.fetchall()

        return [
            {
                "date": row["scan_day"],
                "total": row["total"]
            }
            for row in records
        ]

    finally:

        connection.close()


# ==========================================
# SCAN TYPE STATISTICS
# ==========================================

def get_scan_type_stats(user_id=None):

    connection = get_connection()

    try:

        cursor = connection.cursor()

        query = """
            SELECT
                scan_type,
                COUNT(*) AS total
            FROM scan_history
        """

        if user_id is not None:

            cursor.execute(
                query + """
                    WHERE user_id = ?
                    GROUP BY scan_type
                    ORDER BY scan_type
                """,
                (user_id,)
            )

        else:

            cursor.execute(
                query + """
                    GROUP BY scan_type
                    ORDER BY scan_type
                """
            )

        records = cursor.fetchall()

        return [
            {
                "scan_type": row["scan_type"],
                "total": row["total"]
            }
            for row in records
        ]

    finally:

        connection.close()


# ==========================================
# RUN DATABASE
# ==========================================

if __name__ == "__main__":

    create_tables()

    print("\nDatabase Path:")
    print(DB_PATH)

    print("\nDashboard Statistics:")
    print(get_dashboard_stats())

    print("\nPrediction Chart Data:")
    print(get_chart_data())

    print("\nDaily Statistics:")
    print(get_daily_stats())

    print("\nScan Type Statistics:")
    print(get_scan_type_stats())
