import json
import sqlite3
import contextvars
import threading
import time
from datetime import datetime
from typing import List, Dict, Any, Optional
import logging

from smm_engine.config import SQLITE_DB_PATH, DATABASE_URL

logger = logging.getLogger(__name__)

# Context-local connection storage to reuse connection within the same task/request
# and avoid concurrent database access conflicts or connection exhaustion.
_conn_var = contextvars.ContextVar("db_connection", default=None)

class ConnectionProxy:
    """Wrapper that prevents closing the connection prematurely in helper methods"""
    def __init__(self, conn):
        self._conn = conn
        self._thread_id = threading.get_ident()

    def __getattr__(self, name):
        return getattr(self._conn, name)

    def close(self):
        # Prevent closing to keep connection cached/alive in context
        pass

    def real_close(self):
        # Actually close the connection
        self._conn.close()

class DatabaseManager:
    _initialized_dbs = set()

    def __init__(self):
        self.use_postgres = bool(DATABASE_URL)
        _conn_var.set(None)

    def close_current(self):
        """Manually closes the context-cached connection if any"""
        conn = _conn_var.get()
        if conn:
            try:
                conn.real_close()
            except Exception:
                pass
            _conn_var.set(None)

    def _get_recoverable_errors(self) -> tuple[type[BaseException], ...]:
        errors: list[type[BaseException]] = [
            sqlite3.OperationalError,
            sqlite3.InterfaceError,
        ]
        if self.use_postgres:
            import psycopg2
            errors.extend([psycopg2.OperationalError, psycopg2.InterfaceError])
        return tuple(errors)

    def _run_with_retry(self, operation):
        """Execute a DB operation on the context-local connection, reconnecting once on stale-connection errors."""
        recoverable = self._get_recoverable_errors()
        for attempt in range(2):
            conn = self._get_connection()
            try:
                return operation(conn)
            except recoverable:
                if attempt == 0:
                    self.close_current()
                    continue
                raise
            finally:
                conn.close()

    def ping(self) -> bool:
        """Verify that the configured database accepts a minimal read query."""
        def _op(conn):
            cursor = conn.cursor()
            try:
                cursor.execute("SELECT 1")
                row = cursor.fetchone()
                return bool(row and row[0] == 1)
            finally:
                cursor.close()

        return self._run_with_retry(_op)

    def _get_connection(self):
        conn = _conn_var.get()

        # 1. Reuse cached connection without a proactive SELECT 1 round-trip
        if conn:
            if not self.use_postgres and conn._thread_id != threading.get_ident():
                # SQLite connections are bound to their creator thread; when a
                # contextvars copy crosses threads (e.g. FastAPI TestClient),
                # drop the reference in this thread without closing the parent's.
                _conn_var.set(None)
            else:
                return conn

        # 2. Establish a new connection and cache it as a proxy
        db_key = DATABASE_URL if self.use_postgres else SQLITE_DB_PATH
        need_init = db_key not in DatabaseManager._initialized_dbs
        
        if self.use_postgres:
            import psycopg2
            try:
                new_conn = psycopg2.connect(DATABASE_URL)
                new_conn.autocommit = True  # Enable autocommit to prevent transactions from hanging open
                proxy = ConnectionProxy(new_conn)
                _conn_var.set(proxy)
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
            new_conn = sqlite3.connect(SQLITE_DB_PATH)
            new_conn.isolation_level = None  # Enable autocommit for SQLite
            proxy = ConnectionProxy(new_conn)
            _conn_var.set(proxy)

        # 3. Lazily initialize DB if it has not been done yet
        if need_init:
            DatabaseManager._initialized_dbs.add(db_key)
            try:
                self._init_db()
            except Exception as e:
                DatabaseManager._initialized_dbs.remove(db_key)
                raise e

        return proxy

    def _init_db(self):
        """Initializes tables if they do not exist"""
        conn = self._get_connection()
        cursor = conn.cursor()
        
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

        # Keep hot read paths efficient as history grows. These statements are
        # supported by both SQLite and PostgreSQL and are safe to run on every
        # fresh database initialization.
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_news_items_url ON news_items(url)"
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_news_items_status_score_created "
            "ON news_items(status, score DESC, created_at DESC)"
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_news_items_created_at "
            "ON news_items(created_at DESC)"
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_news_items_status_created "
            "ON news_items(status, created_at DESC)"
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_news_items_status_published_at "
            "ON news_items(status, published_at)"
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
        cursor.close()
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

        def _op(conn):
            cursor = conn.cursor()
            try:
                cursor.execute(query, (name, owner, locked_until, now))
                conn.commit()
                return cursor.rowcount == 1
            finally:
                cursor.close()

        return self._run_with_retry(_op)

    def release_lease(self, name: str, owner: str) -> bool:
        """Release a lease only when it is still owned by this caller."""
        placeholder = "%s" if self.use_postgres else "?"
        query = (
            f"DELETE FROM pipeline_leases WHERE name = {placeholder} "
            f"AND owner = {placeholder}"
        )

        def _op(conn):
            cursor = conn.cursor()
            try:
                cursor.execute(query, (name, owner))
                conn.commit()
                return cursor.rowcount == 1
            finally:
                cursor.close()

        return self._run_with_retry(_op)

    def get_setting(self, key: str, default: Any = None) -> Any:
        """Retrieves an application setting"""
        param_placeholder = "%s" if self.use_postgres else "?"

        def _op(conn):
            cursor = conn.cursor()
            try:
                cursor.execute(
                    f"SELECT value FROM app_settings WHERE key = {param_placeholder}",
                    (key,),
                )
                row = cursor.fetchone()
                return row[0] if row else default
            finally:
                cursor.close()

        return self._run_with_retry(_op)

    def set_setting(self, key: str, value: Any):
        """Sets an application setting"""
        def _op(conn):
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

        self._run_with_retry(_op)

    def clear_all_news(self):
        """Clears all news items from database to allow testing duplicate re-scraping"""
        def _op(conn):
            cursor = conn.cursor()
            try:
                cursor.execute("DELETE FROM news_items;")
                conn.commit()
            finally:
                cursor.close()

        self._run_with_retry(_op)

    def is_duplicate(self, source: str, source_id: str, url: str = None) -> bool:
        """Checks if a story has already been parsed before"""
        placeholder = "%s" if self.use_postgres else "?"

        def _op(conn):
            cursor = conn.cursor()
            try:
                # Check by source & source_id
                cursor.execute(
                    f"SELECT id FROM news_items WHERE source = {placeholder} AND source_id = {placeholder}",
                    (source, source_id),
                )
                if cursor.fetchone():
                    return True

                # Also check by URL if provided
                if url:
                    cursor.execute(
                        f"SELECT id FROM news_items WHERE url = {placeholder}",
                        (url,),
                    )
                    if cursor.fetchone():
                        return True

                return False
            finally:
                cursor.close()

        return self._run_with_retry(_op)

    def find_existing_duplicates(
        self,
        items: List[Any],
        batch_size: int = 200,
    ) -> tuple[set[tuple[str, str]], set[str]]:
        """Batch-check existing (source, source_id) pairs and non-empty URLs."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if not items:
            return set(), set()

        source_keys: List[tuple[str, str]] = []
        seen_source_keys: set[tuple[str, str]] = set()
        urls: List[str] = []
        seen_urls: set[str] = set()

        for item in items:
            if isinstance(item, dict):
                source = item.get("source")
                source_id = item.get("source_id")
                url = item.get("url")
            elif isinstance(item, (tuple, list)):
                source = item[0] if len(item) > 0 else None
                source_id = item[1] if len(item) > 1 else None
                url = item[2] if len(item) > 2 else None
            else:
                source = getattr(item, "source", None)
                source_id = getattr(item, "source_id", None)
                url = getattr(item, "url", None)

            if source is not None and source_id is not None:
                key = (source, source_id)
                if key not in seen_source_keys:
                    seen_source_keys.add(key)
                    source_keys.append(key)

            if url and url not in seen_urls:
                seen_urls.add(url)
                urls.append(url)

        if not source_keys and not urls:
            return set(), set()

        placeholder = "%s" if self.use_postgres else "?"

        def _op(conn):
            matched_keys: set[tuple[str, str]] = set()
            matched_urls: set[str] = set()
            cursor = conn.cursor()
            try:
                for start in range(0, len(source_keys), batch_size):
                    chunk = source_keys[start : start + batch_size]
                    values_sql = ", ".join(
                        f"({placeholder}, {placeholder})" for _ in chunk
                    )
                    params = [val for pair in chunk for val in pair]
                    cursor.execute(
                        f"SELECT source, source_id FROM news_items "
                        f"WHERE (source, source_id) IN (VALUES {values_sql})",
                        params,
                    )
                    for row in cursor.fetchall():
                        matched_keys.add((row[0], row[1]))

                for start in range(0, len(urls), batch_size):
                    chunk = urls[start : start + batch_size]
                    placeholders = ", ".join(placeholder for _ in chunk)
                    cursor.execute(
                        f"SELECT url FROM news_items WHERE url IN ({placeholders})",
                        chunk,
                    )
                    for row in cursor.fetchall():
                        if row[0]:
                            matched_urls.add(row[0])
            finally:
                cursor.close()
            return matched_keys, matched_urls

        return self._run_with_retry(_op)

    def save_news_item(self, source: str, source_id: str, title: str, url: str, raw_data: Dict[str, Any]) -> int:
        """Saves a parsed news item to the database"""
        raw_json = json.dumps(raw_data, ensure_ascii=False)
        now = datetime.now()
        db_now = now if self.use_postgres else now.isoformat()

        def _op(conn):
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
                        (source, source_id, title, url, raw_json, db_now),
                    )
                    res = cursor.fetchone()
                    item_id = res[0] if res else None
                else:
                    cursor.execute(
                        """
                        INSERT OR IGNORE INTO news_items (source, source_id, title, url, raw_data, created_at)
                        VALUES (?, ?, ?, ?, ?, ?);
                        """,
                        (source, source_id, title, url, raw_json, db_now),
                    )
                    item_id = cursor.lastrowid

                conn.commit()
                return item_id
            finally:
                cursor.close()

        try:
            return self._run_with_retry(_op)
        except Exception as e:
            logger.error(f"Error saving news item: {e}")
            return None

    def update_scoring(self, item_id: int, score: int, reason: str, status: str = 'parsed'):
        """Updates scoring info for a specific news item"""
        param_placeholder = "%s" if self.use_postgres else "?"
        query = f"""
            UPDATE news_items 
            SET score = {param_placeholder}, score_reason = {param_placeholder}, status = {param_placeholder}
            WHERE id = {param_placeholder}
        """

        def _op(conn):
            cursor = conn.cursor()
            try:
                cursor.execute(query, (score, reason, status, item_id))
                conn.commit()
            finally:
                cursor.close()

        self._run_with_retry(_op)

    def save_adapted_content(self, item_id: int, title: str, text: str, status: str = 'pending_review'):
        """Saves generated adapted content"""
        param_placeholder = "%s" if self.use_postgres else "?"
        query = f"""
            UPDATE news_items 
            SET adapted_title = {param_placeholder}, adapted_text = {param_placeholder}, status = {param_placeholder}
            WHERE id = {param_placeholder}
        """

        def _op(conn):
            cursor = conn.cursor()
            try:
                cursor.execute(query, (title, text, status, item_id))
                conn.commit()
            finally:
                cursor.close()

        self._run_with_retry(_op)

    def save_media_info(self, item_id: int, media_url: str, media_type: str):
        """Saves generated media information"""
        param_placeholder = "%s" if self.use_postgres else "?"
        query = f"""
            UPDATE news_items 
            SET media_url = {param_placeholder}, media_type = {param_placeholder}
            WHERE id = {param_placeholder}
        """

        def _op(conn):
            cursor = conn.cursor()
            try:
                cursor.execute(query, (media_url, media_type, item_id))
                conn.commit()
            finally:
                cursor.close()

        self._run_with_retry(_op)

    def mark_published(self, item_id: int):
        """Marks a story as published"""
        param_placeholder = "%s" if self.use_postgres else "?"
        now = datetime.now()
        db_now = now if self.use_postgres else now.isoformat()
        query = f"""
            UPDATE news_items 
            SET status = 'published', published_at = {param_placeholder}
            WHERE id = {param_placeholder}
        """

        def _op(conn):
            cursor = conn.cursor()
            try:
                cursor.execute(query, (db_now, item_id))
                conn.commit()
            finally:
                cursor.close()

        self._run_with_retry(_op)

    def get_queue(self, status: str = 'pending_review', limit: int = 10) -> List[Dict[str, Any]]:
        """Gets items in queue with specific status"""
        param_placeholder = "%s" if self.use_postgres else "?"
        # For rejected items, show latest first. For pending_review/parsed, show highest scored first.
        order_by = "created_at DESC" if status == "rejected" else "score DESC, created_at DESC"

        def _op(conn):
            cursor = conn.cursor()
            try:
                cursor.execute(
                    f"SELECT id, source, source_id, title, url, score, score_reason, status, adapted_title, adapted_text, media_url, media_type, raw_data, created_at "
                    f"FROM news_items WHERE status = {param_placeholder} ORDER BY {order_by} LIMIT {limit}",
                    (status,),
                )
                columns = [col[0] for col in cursor.description]
                return [dict(zip(columns, row)) for row in cursor.fetchall()]
            finally:
                cursor.close()

        return self._run_with_retry(_op)

    def get_by_id(self, item_id: int) -> Optional[Dict[str, Any]]:
        """Retrieves a news item by its ID"""
        param_placeholder = "%s" if self.use_postgres else "?"

        def _op(conn):
            cursor = conn.cursor()
            try:
                cursor.execute(
                    f"SELECT id, source, source_id, title, url, score, score_reason, status, adapted_title, adapted_text, media_url, media_type, raw_data, created_at "
                    f"FROM news_items WHERE id = {param_placeholder}",
                    (item_id,),
                )
                columns = [col[0] for col in cursor.description]
                row = cursor.fetchone()
                return dict(zip(columns, row)) if row else None
            finally:
                cursor.close()

        return self._run_with_retry(_op)

    def get_recent_items(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Retrieves recent titles and URLs for fuzzy deduplication"""
        param_placeholder = "%s" if self.use_postgres else "?"

        def _op(conn):
            cursor = conn.cursor()
            try:
                cursor.execute(
                    f"SELECT id, title, url FROM news_items ORDER BY created_at DESC LIMIT {param_placeholder}",
                    (limit,),
                )
                columns = [col[0] for col in cursor.description]
                return [dict(zip(columns, row)) for row in cursor.fetchall()]
            finally:
                cursor.close()

        return self._run_with_retry(_op)

    def get_publication_stats(self) -> List[Dict[str, Any]]:
        """Retrieves publication counts grouped by day for the last 7 days"""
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

        def _op(conn):
            cursor = conn.cursor()
            try:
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
                        "count": row[1],
                    })
                return results
            finally:
                cursor.close()

        return self._run_with_retry(_op)

    def get_stats(self) -> dict:
        """Gets count of news items by status"""
        def _op(conn):
            stats = {
                "parsed": 0,
                "pending_review": 0,
                "published": 0,
                "rejected": 0,
            }
            cursor = conn.cursor()
            try:
                cursor.execute(
                    "SELECT status, COUNT(id) FROM news_items GROUP BY status"
                )
                for status, count in cursor.fetchall():
                    if status in stats:
                        stats[status] = int(count)
            finally:
                cursor.close()
            return stats

        return self._run_with_retry(_op)
