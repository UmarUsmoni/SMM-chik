import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from typing import List, Dict, Any, Optional
import logging

from smm_engine.config import SQLITE_DB_PATH, DATABASE_URL

logger = logging.getLogger(__name__)


class DatabaseManager:
    _initialized_dbs = set()
    _init_lock = threading.Lock()

    def __init__(self):
        self.use_postgres = bool(DATABASE_URL)

    def close_current(self):
        """No-op kept for backward compatibility; connections are now scoped per call."""
        return None

    @contextmanager
    def _connection(self):
        """Open a thread-local per-call connection and always close it on exit."""
        conn = self._get_connection()
        try:
            yield conn
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def ping(self) -> bool:
        """Verify that the configured database accepts a minimal read query."""
        with self._connection() as conn:
            cursor = conn.cursor()
            try:
                cursor.execute("SELECT 1")
                row = cursor.fetchone()
                return bool(row and row[0] == 1)
            finally:
                cursor.close()

    def _get_connection(self):
        """Establish a fresh per-call connection safe for worker threads."""
        db_key = DATABASE_URL if self.use_postgres else SQLITE_DB_PATH

        if self.use_postgres:
            import psycopg2
            try:
                new_conn = psycopg2.connect(DATABASE_URL)
                new_conn.autocommit = True  # Enable autocommit to prevent transactions from hanging open
            except Exception as e:
                logger.error("\n" + "="*80 + "\n" +
                             f"❌ DATABASE CONNECTION ERROR:\n"
                             f"Failed to connect to the PostgreSQL database using DATABASE_URL.\n"
                             f"Error details: {e}\n"
                             f"Make sure you are using the Supabase Connection Pooler (port 6543) instead of direct connection (port 5432).\n"
                             f"Direct connections (5432) do not support IPv4 on Render's free tier.\n" +
                             "="*80 + "\n")
                raise RuntimeError(
                    f"❌ DATABASE CONNECTION ERROR: Failed to connect to the database. "
                    f"Ensure DATABASE_URL is correct and uses port 6543. Original error: {e}"
                ) from e
        else:
            new_conn = sqlite3.connect(SQLITE_DB_PATH, timeout=30.0)
            new_conn.isolation_level = None  # Enable autocommit for SQLite
            new_conn.execute("PRAGMA busy_timeout = 30000")

        # Lazily initialize DB schema once per db_key under a lock so concurrent
        # worker threads cannot race on DDL statements.
        if db_key not in DatabaseManager._initialized_dbs:
            with DatabaseManager._init_lock:
                if db_key not in DatabaseManager._initialized_dbs:
                    try:
                        self._init_db(new_conn)
                        DatabaseManager._initialized_dbs.add(db_key)
                    except Exception:
                        try:
                            new_conn.close()
                        except Exception:
                            pass
                        raise

        return new_conn

    def _init_db(self, conn=None):
        """Initializes tables if they do not exist"""
        owns_conn = conn is None
        if owns_conn:
            conn = self._get_connection()
        cursor = conn.cursor()
        try:
            if not self.use_postgres and SQLITE_DB_PATH != ":memory:":
                try:
                    cursor.execute("PRAGMA journal_mode = WAL")
                except Exception as e:
                    logger.warning(f"Could not enable SQLite WAL mode: {e}")

            # SQL for tables (supports syntax dialect for both sqlite and postgres)
            if self.use_postgres:
                create_table_sql = """
                CREATE TABLE IF NOT EXISTS news_items (
                    id SERIAL PRIMARY KEY,
                    source VARCHAR(50) NOT NULL,
                    source_id VARCHAR(100) NOT NULL,
                    title TEXT NOT NULL,
                    url TEXT,
                    raw_data TEXT,
                    score INTEGER DEFAULT 0,
                    score_reason TEXT,
                    status VARCHAR(30) DEFAULT 'parsed',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    published_at TIMESTAMP,
                    adapted_title TEXT,
                    adapted_text TEXT,
                    media_url TEXT,
                    media_type VARCHAR(50),
                    UNIQUE(source, source_id)
                );
                CREATE TABLE IF NOT EXISTS app_settings (
                    key VARCHAR(100) PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS pipeline_leases (
                    name VARCHAR(100) PRIMARY KEY,
                    owner VARCHAR(64) NOT NULL,
                    locked_until DOUBLE PRECISION NOT NULL
                );
                """
            else:
                create_table_sql = """
                CREATE TABLE IF NOT EXISTS news_items (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    url TEXT,
                    raw_data TEXT,
                    score INTEGER DEFAULT 0,
                    score_reason TEXT,
                    status TEXT DEFAULT 'parsed',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    published_at TIMESTAMP,
                    adapted_title TEXT,
                    adapted_text TEXT,
                    media_url TEXT,
                    media_type TEXT,
                    UNIQUE(source, source_id)
                );
                CREATE TABLE IF NOT EXISTS app_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS pipeline_leases (
                    name TEXT PRIMARY KEY,
                    owner TEXT NOT NULL,
                    locked_until REAL NOT NULL
                );
                """
            
            # Execute each statement separately for compatibility (especially with multiple statements in sqlite)
            for statement in create_table_sql.strip().split(";"):
                if statement.strip():
                    cursor.execute(statement)

            # Keep the two hottest read paths efficient as the history grows. These
            # statements are supported by both SQLite and PostgreSQL and are safe to
            # run on every fresh database initialization.
            cursor.execute(
                "CREATE INDEX IF NOT EXISTS idx_news_items_url ON news_items(url)"
            )
            cursor.execute(
                "CREATE INDEX IF NOT EXISTS idx_news_items_status_score_created "
                "ON news_items(status, score DESC, created_at DESC)"
            )
            
            if self.use_postgres:
                try:
                    cursor.execute("ALTER TABLE news_items ENABLE ROW LEVEL SECURITY;")
                    cursor.execute("ALTER TABLE app_settings ENABLE ROW LEVEL SECURITY;")
                    cursor.execute("ALTER TABLE pipeline_leases ENABLE ROW LEVEL SECURITY;")
                    logger.info("Successfully enabled Row Level Security (RLS) on application tables.")
                except Exception as e:
                    logger.warning(f"Could not enable Row Level Security (RLS) on tables: {e}")

            conn.commit()
        finally:
            cursor.close()
            if owns_conn:
                conn.close()

    def acquire_lease(
        self,
        name: str,
        owner: str,
        ttl_seconds: float,
    ) -> bool:
        """Atomically acquire or take over an expired cross-process lease."""
        if not name or len(name) > 100:
            raise ValueError("Lease name must contain 1-100 characters")
        if not owner or len(owner) > 64:
            raise ValueError("Lease owner must contain 1-64 characters")
        if ttl_seconds <= 0:
            raise ValueError("Lease TTL must be positive")

        now = time.time()
        locked_until = now + float(ttl_seconds)
        placeholder = "%s" if self.use_postgres else "?"
        query = f"""
            INSERT INTO pipeline_leases (name, owner, locked_until)
            VALUES ({placeholder}, {placeholder}, {placeholder})
            ON CONFLICT (name) DO UPDATE
            SET owner = EXCLUDED.owner, locked_until = EXCLUDED.locked_until
            WHERE pipeline_leases.locked_until <= {placeholder}
        """

        with self._connection() as conn:
            cursor = conn.cursor()
            try:
                cursor.execute(query, (name, owner, locked_until, now))
                conn.commit()
                return cursor.rowcount == 1
            finally:
                cursor.close()

    def release_lease(self, name: str, owner: str) -> bool:
        """Release a lease only when it is still owned by this caller."""
        placeholder = "%s" if self.use_postgres else "?"
        query = (
            f"DELETE FROM pipeline_leases WHERE name = {placeholder} "
            f"AND owner = {placeholder}"
        )

        with self._connection() as conn:
            cursor = conn.cursor()
            try:
                cursor.execute(query, (name, owner))
                conn.commit()
                return cursor.rowcount == 1
            finally:
                cursor.close()

    def get_setting(self, key: str, default: Any = None) -> Any:
        """Retrieves an application setting"""
        with self._connection() as conn:
            cursor = conn.cursor()
            try:
                param_placeholder = "%s" if self.use_postgres else "?"
                cursor.execute(f"SELECT value FROM app_settings WHERE key = {param_placeholder}", (key,))
                row = cursor.fetchone()
                return row[0] if row else default
            finally:
                cursor.close()

    def set_setting(self, key: str, value: Any):
        """Sets an application setting"""
        with self._connection() as conn:
            cursor = conn.cursor()
            try:
                if self.use_postgres:
                    query = """
                        INSERT INTO app_settings (key, value) VALUES (%s, %s)
                        ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value;
                    """
                    cursor.execute(query, (key, str(value)))
                else:
                    query = """
                        INSERT OR REPLACE INTO app_settings (key, value) VALUES (?, ?);
                    """
                    cursor.execute(query, (key, str(value)))

                conn.commit()
            finally:
                cursor.close()

    def clear_all_news(self):
        """Clears all news items from database to allow testing duplicate re-scraping"""
        with self._connection() as conn:
            cursor = conn.cursor()
            try:
                cursor.execute("DELETE FROM news_items;")
                conn.commit()
            finally:
                cursor.close()

    def is_duplicate(self, source: str, source_id: str, url: str = None) -> bool:
        """Checks if a story has already been parsed before"""
        with self._connection() as conn:
            cursor = conn.cursor()
            try:
                placeholder = "%s" if self.use_postgres else "?"

                # Check by source & source_id
                cursor.execute(f"SELECT id FROM news_items WHERE source = {placeholder} AND source_id = {placeholder}", (source, source_id))
                row = cursor.fetchone()
                if row:
                    return True

                # Also check by URL if provided
                if url:
                    cursor.execute(f"SELECT id FROM news_items WHERE url = {placeholder}", (url,))
                    row = cursor.fetchone()
                    if row:
                        return True

                return False
            finally:
                cursor.close()

    def save_news_item(self, source: str, source_id: str, title: str, url: str, raw_data: Dict[str, Any]) -> int:
        """Saves a parsed news item to the database"""
        raw_json = json.dumps(raw_data, ensure_ascii=False)
        now = datetime.now()
        db_now = now if self.use_postgres else now.isoformat()

        with self._connection() as conn:
            cursor = conn.cursor()
            try:
                if self.use_postgres:
                    cursor.execute(
                        """
                        INSERT INTO news_items (source, source_id, title, url, raw_data, created_at)
                        VALUES (%s, %s, %s, %s, %s, %s)
                        ON CONFLICT (source, source_id) DO NOTHING
                        RETURNING id;
                        """,
                        (source, source_id, title, url, raw_json, db_now)
                    )
                    res = cursor.fetchone()
                    item_id = res[0] if res else None
                else:
                    cursor.execute(
                        """
                        INSERT OR IGNORE INTO news_items (source, source_id, title, url, raw_data, created_at)
                        VALUES (?, ?, ?, ?, ?, ?);
                        """,
                        (source, source_id, title, url, raw_json, db_now)
                    )
                    item_id = cursor.lastrowid

                conn.commit()
                return item_id
            except Exception as e:
                logger.error(f"Error saving news item: {e}")
                return None
            finally:
                cursor.close()

    def update_scoring(self, item_id: int, score: int, reason: str, status: str = 'parsed'):
        """Updates scoring info for a specific news item"""
        with self._connection() as conn:
            cursor = conn.cursor()
            try:
                param_placeholder = "%s" if self.use_postgres else "?"
                query = f"""
                    UPDATE news_items 
                    SET score = {param_placeholder}, score_reason = {param_placeholder}, status = {param_placeholder}
                    WHERE id = {param_placeholder}
                """

                cursor.execute(query, (score, reason, status, item_id))
                conn.commit()
            finally:
                cursor.close()

    def save_adapted_content(self, item_id: int, title: str, text: str, status: str = 'pending_review'):
        """Saves generated adapted content"""
        with self._connection() as conn:
            cursor = conn.cursor()
            try:
                param_placeholder = "%s" if self.use_postgres else "?"
                query = f"""
                    UPDATE news_items 
                    SET adapted_title = {param_placeholder}, adapted_text = {param_placeholder}, status = {param_placeholder}
                    WHERE id = {param_placeholder}
                """

                cursor.execute(query, (title, text, status, item_id))
                conn.commit()
            finally:
                cursor.close()

    def save_media_info(self, item_id: int, media_url: str, media_type: str):
        """Saves generated media information"""
        with self._connection() as conn:
            cursor = conn.cursor()
            try:
                param_placeholder = "%s" if self.use_postgres else "?"
                query = f"""
                    UPDATE news_items 
                    SET media_url = {param_placeholder}, media_type = {param_placeholder}
                    WHERE id = {param_placeholder}
                """

                cursor.execute(query, (media_url, media_type, item_id))
                conn.commit()
            finally:
                cursor.close()

    def mark_published(self, item_id: int):
        """Marks a story as published"""
        with self._connection() as conn:
            cursor = conn.cursor()
            try:
                param_placeholder = "%s" if self.use_postgres else "?"
                now = datetime.now()
                db_now = now if self.use_postgres else now.isoformat()
                query = f"""
                    UPDATE news_items 
                    SET status = 'published', published_at = {param_placeholder}
                    WHERE id = {param_placeholder}
                """

                cursor.execute(query, (db_now, item_id))
                conn.commit()
            finally:
                cursor.close()

    def get_queue(self, status: str = 'pending_review', limit: int = 10) -> List[Dict[str, Any]]:
        """Gets items in queue with specific status"""
        with self._connection() as conn:
            cursor = conn.cursor()
            try:
                param_placeholder = "%s" if self.use_postgres else "?"
                # For rejected items, show latest first. For pending_review/parsed, show highest scored first.
                order_by = "created_at DESC" if status == "rejected" else "score DESC, created_at DESC"

                cursor.execute(
                    f"SELECT id, source, source_id, title, url, score, score_reason, status, adapted_title, adapted_text, media_url, media_type, raw_data, created_at "
                    f"FROM news_items WHERE status = {param_placeholder} ORDER BY {order_by} LIMIT {limit}",
                    (status,)
                )

                columns = [col[0] for col in cursor.description]
                results = []
                for row in cursor.fetchall():
                    results.append(dict(zip(columns, row)))

                return results
            finally:
                cursor.close()

    def get_by_id(self, item_id: int) -> Optional[Dict[str, Any]]:
        """Retrieves a news item by its ID"""
        with self._connection() as conn:
            cursor = conn.cursor()
            try:
                param_placeholder = "%s" if self.use_postgres else "?"
                cursor.execute(
                    f"SELECT id, source, source_id, title, url, score, score_reason, status, adapted_title, adapted_text, media_url, media_type, raw_data, created_at "
                    f"FROM news_items WHERE id = {param_placeholder}",
                    (item_id,)
                )

                columns = [col[0] for col in cursor.description]
                row = cursor.fetchone()

                if row:
                    return dict(zip(columns, row))
                return None
            finally:
                cursor.close()

    def get_recent_items(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Retrieves recent titles and URLs for fuzzy deduplication"""
        with self._connection() as conn:
            cursor = conn.cursor()
            try:
                param_placeholder = "%s" if self.use_postgres else "?"
                cursor.execute(
                    f"SELECT id, title, url FROM news_items ORDER BY created_at DESC LIMIT {param_placeholder}",
                    (limit,)
                )

                columns = [col[0] for col in cursor.description]
                results = []
                for row in cursor.fetchall():
                    results.append(dict(zip(columns, row)))

                return results
            finally:
                cursor.close()

    def get_publication_stats(self) -> List[Dict[str, Any]]:
        """Retrieves publication counts grouped by day for the last 7 days"""
        with self._connection() as conn:
            cursor = conn.cursor()
            try:
                # SQLite uses date(published_at), PostgreSQL date(published_at) or CAST(published_at AS DATE)
                # DATE(published_at) is compatible with both.
                query = """
                    SELECT DATE(published_at) as pub_date, COUNT(id) as pub_count 
                    FROM news_items 
                    WHERE status = 'published' AND published_at IS NOT NULL 
                    GROUP BY pub_date 
                    ORDER BY pub_date ASC 
                    LIMIT 7
                """

                cursor.execute(query)
                results = []
                for row in cursor.fetchall():
                    pub_date = row[0]
                    # Convert date/datetime object to string for JSON serialization
                    if pub_date is not None:
                        if hasattr(pub_date, "isoformat"):
                            pub_date = pub_date.isoformat()
                        else:
                            pub_date = str(pub_date)
                    else:
                        pub_date = ""

                    results.append({
                        "date": pub_date,
                        "count": row[1]
                    })

                return results
            finally:
                cursor.close()

    def get_stats(self) -> dict:
        """Gets count of news items by status"""
        with self._connection() as conn:
            cursor = conn.cursor()
            try:
                placeholder = "%s" if self.use_postgres else "?"
                stats = {}
                for status in ['parsed', 'pending_review', 'published', 'rejected']:
                    cursor.execute(f"SELECT COUNT(id) FROM news_items WHERE status = {placeholder}", (status,))
                    stats[status] = cursor.fetchone()[0]
                return stats
            finally:
                cursor.close()
