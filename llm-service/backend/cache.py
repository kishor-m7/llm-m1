#SHA-256 
import hashlib
import json
import os
import sqlite3
import time

from pathlib import Path

from dotenv import load_dotenv
from config import load_providers

from contextlib import contextmanager

load_dotenv()

# Database location
DB_PATH = Path(
    os.getenv(
        "CACHE_DB_PATH",
        str(Path(__file__).resolve().parent / "cache.db")
    )
)

# Cache expiry in seconds
CACHE_TTL = int(os.getenv("CACHE_TTL", "3600"))

@contextmanager
def get_connection():

    connection = sqlite3.connect(DB_PATH)

    connection.row_factory = sqlite3.Row

    try:
        yield connection
        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


def initialize_cache():

    with get_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS cache_entries (
                cache_key TEXT PRIMARY KEY,
                endpoint TEXT NOT NULL,
                response_json TEXT NOT NULL,
                created_at REAL NOT NULL,
                expires_at REAL NOT NULL
            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_cache_expiry
            ON cache_entries(expires_at)
        """)

    print("SQLite cache initialized.")


def generate_cache_key(endpoint, messages):

    providers = load_providers()

    provider_configuration = [
        {
            "name": provider.name,
            "model": provider.model
        }
        for provider in providers
    ]

    cache_data = {
        "version": "v1",
        "endpoint": endpoint,
        "messages": messages,
        "providers": provider_configuration
    }

    serialized = json.dumps(
        cache_data,
        sort_keys=True,
        ensure_ascii=False
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


def get_cached(endpoint, messages):

    cache_key = generate_cache_key(endpoint, messages)

    current_time = time.time()

    with get_connection() as connection:

        row = connection.execute(
            """
            SELECT response_json, created_at, expires_at
            FROM cache_entries
            WHERE cache_key = ?
            """,
            (cache_key,)
        ).fetchone()

        if row is None:
            return None

        if row["expires_at"] <= current_time:

            connection.execute(
                "DELETE FROM cache_entries WHERE cache_key = ?",
                (cache_key,)
            )

            return None

        return {
            "data": json.loads(row["response_json"]),
            "created_at": row["created_at"],
            "expires_at": row["expires_at"],
            "cache_age_seconds": round(
                current_time - row["created_at"], 3
            )
        }


def save_cached(endpoint, messages, response_data):

    cache_key = generate_cache_key(endpoint, messages)

    current_time = time.time()

    expires_at = current_time + CACHE_TTL

    serialized_response = json.dumps(
        response_data,
        ensure_ascii=False
    )

    with get_connection() as connection:

        connection.execute(
            """
            INSERT OR REPLACE INTO cache_entries
            (
                cache_key,
                endpoint,
                response_json,
                created_at,
                expires_at
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                cache_key,
                endpoint,
                serialized_response,
                current_time,
                expires_at
            )
        )

    print(f"Cache saved: {endpoint}")


def clear_expired():

    current_time = time.time()

    with get_connection() as connection:

        cursor = connection.execute(
            """
            DELETE FROM cache_entries
            WHERE expires_at <= ?
            """,
            (current_time,)
        )

        return cursor.rowcount


def get_cache_stats():

    current_time = time.time()

    with get_connection() as connection:

        total = connection.execute(
            "SELECT COUNT(*) FROM cache_entries"
        ).fetchone()[0]

        valid = connection.execute(
            """
            SELECT COUNT(*) FROM cache_entries
            WHERE expires_at > ?
            """,
            (current_time,)
        ).fetchone()[0]

        expired = total - valid

    return {
        "total_entries": total,
        "valid_entries": valid,
        "expired_entries": expired,
        "ttl_seconds": CACHE_TTL
    }


# Initialize database when this module loads
initialize_cache()
