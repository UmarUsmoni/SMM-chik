import sqlite3
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from smm_engine.pipeline import SMMPipeline
from smm_engine.scrapers.base import NewsItem
from smm_engine.storage.database import ConnectionProxy, DatabaseManager, _conn_var


def _explain_query_plan(db_path: str, query: str, params=()) -> list[str]:
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(f"EXPLAIN QUERY PLAN {query}", params).fetchall()
    return [row[3] for row in rows]


def _seed_news_items(db: DatabaseManager, count: int = 200):
    statuses = ["parsed", "pending_review", "published", "rejected"]
    for i in range(count):
        item_id = db.save_news_item(
            "hackernews",
            f"seed_{i}",
            f"Seed Title {i}",
            f"https://example.com/seed/{i}",
            {"idx": i},
        )
        status = statuses[i % len(statuses)]
        if status == "published":
            db.mark_published(item_id)
        else:
            db.update_scoring(item_id, 50 + (i % 50), "seeded", status=status)


def test_explain_query_plans_use_secondary_indexes(tmp_path):
    db_file = tmp_path / "plans.db"
    with patch("smm_engine.storage.database.SQLITE_DB_PATH", str(db_file)):
        db = DatabaseManager()
        _seed_news_items(db, count=200)
        db.close_current()

    with sqlite3.connect(db_file) as conn:
        index_names = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index'"
            ).fetchall()
        }

    assert {
        "idx_news_items_url",
        "idx_news_items_status_score_created",
        "idx_news_items_created_at",
        "idx_news_items_status_created",
        "idx_news_items_status_published_at",
    }.issubset(index_names)

    recent_plan = _explain_query_plan(
        str(db_file),
        "SELECT id, title, url FROM news_items ORDER BY created_at DESC LIMIT ?",
        (150,),
    )
    assert any(
        "SCAN news_items USING INDEX idx_news_items_created_at" in line
        for line in recent_plan
    ), recent_plan
    assert not any("USE TEMP B-TREE FOR ORDER BY" in line for line in recent_plan), recent_plan

    rejected_plan = _explain_query_plan(
        str(db_file),
        "SELECT id, source, source_id, title, url, score, score_reason, status, "
        "adapted_title, adapted_text, media_url, media_type, raw_data, created_at "
        "FROM news_items WHERE status = ? ORDER BY created_at DESC LIMIT 10",
        ("rejected",),
    )
    assert any(
        "SEARCH news_items USING INDEX idx_news_items_status_created (status=?)" in line
        for line in rejected_plan
    ), rejected_plan
    assert not any("USE TEMP B-TREE FOR ORDER BY" in line for line in rejected_plan), rejected_plan

    pub_stats_plan = _explain_query_plan(
        str(db_file),
        "SELECT DATE(published_at) as pub_date, COUNT(id) as pub_count "
        "FROM news_items "
        "WHERE status = 'published' AND published_at IS NOT NULL "
        "GROUP BY pub_date ORDER BY pub_date ASC LIMIT 7",
    )
    assert any(
        "SEARCH news_items USING COVERING INDEX idx_news_items_status_published_at "
        "(status=? AND published_at>?)" in line
        for line in pub_stats_plan
    ), pub_stats_plan

    stats_plan = _explain_query_plan(
        str(db_file),
        "SELECT status, COUNT(id) FROM news_items GROUP BY status",
    )
    assert any("USING COVERING INDEX" in line for line in stats_plan), stats_plan


def test_get_stats_single_query_and_zero_defaults(tmp_path):
    db_file = tmp_path / "stats.db"
    with patch("smm_engine.storage.database.SQLITE_DB_PATH", str(db_file)):
        db = DatabaseManager()
        assert db.get_stats() == {
            "parsed": 0,
            "pending_review": 0,
            "published": 0,
            "rejected": 0,
        }

        item_a = db.save_news_item("hn", "a", "A", "https://example.com/a", {})
        item_b = db.save_news_item("hn", "b", "B", "https://example.com/b", {})
        db.update_scoring(item_a, 80, "good", status="pending_review")
        db.mark_published(item_b)

        statements: list[str] = []
        conn = db._get_connection()
        conn._conn.set_trace_callback(statements.append)
        try:
            stats = db.get_stats()
        finally:
            conn._conn.set_trace_callback(None)
            db.close_current()

    assert stats == {
        "parsed": 0,
        "pending_review": 1,
        "published": 1,
        "rejected": 0,
    }
    assert len(statements) == 1
    assert "GROUP BY status" in statements[0]


def test_dashboard_view_executes_five_statements_with_zero_select_1(tmp_path):
    import bot.app

    db_file = tmp_path / "dashboard_queries.db"
    statements: list[str] = []
    real_connect = sqlite3.connect

    def traced_connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        conn.set_trace_callback(statements.append)
        return conn

    with patch("smm_engine.storage.database.SQLITE_DB_PATH", str(db_file)):
        bot.app.db = DatabaseManager()
        _seed_news_items(bot.app.db, count=20)
        bot.app.db.close_current()

        with patch(
            "smm_engine.storage.database.sqlite3.connect",
            side_effect=traced_connect,
        ):
            client = TestClient(bot.app.app)
            resp = client.get("/")

    assert resp.status_code == 200
    assert len(statements) == 5, statements
    assert not any(stmt.strip().upper() == "SELECT 1" for stmt in statements), statements


@pytest.mark.asyncio
async def test_pipeline_batches_duplicate_checks_and_hoists_is_paused(tmp_path):
    db_file = tmp_path / "pipeline_queries.db"
    with patch("smm_engine.storage.database.SQLITE_DB_PATH", str(db_file)):
        pipeline = SMMPipeline()
        # Pre-seed 50 existing scraped items and 30 parsed candidates
        scraped_items = [
            NewsItem(
                source="hackernews",
                source_id=f"dup_{i}",
                title=f"Existing Story {i}",
                url=f"https://example.com/dup/{i}",
            )
            for i in range(50)
        ]
        for item in scraped_items:
            item_id = pipeline.db.save_news_item(
                item.source, item.source_id, item.title, item.url, {}
            )
            pipeline.db.update_scoring(item_id, 10, "low", status="rejected")

        for i in range(30):
            item_id = pipeline.db.save_news_item(
                "devto",
                f"cand_{i}",
                f"Candidate Story {i}",
                f"https://example.com/cand/{i}",
                {},
            )
            pipeline.db.update_scoring(item_id, 20, "low score", status="parsed")

        statements: list[str] = []
        conn = pipeline.db._get_connection()
        conn._conn.set_trace_callback(statements.append)
        try:
            with patch(
                "smm_engine.pipeline.run_all_scrapers",
                new=AsyncMock(return_value=scraped_items),
            ):
                summary = await pipeline._run_once()
        finally:
            conn._conn.set_trace_callback(None)
            pipeline.db.close_current()

    assert summary["scraped"] == 50
    assert summary["duplicates"] == 50
    assert not any(stmt.strip().upper() == "SELECT 1" for stmt in statements), statements

    dedup_queries = [
        stmt
        for stmt in statements
        if "WHERE (source, source_id) IN" in stmt or "WHERE url IN" in stmt
    ]
    assert len(dedup_queries) <= 2, dedup_queries

    pause_queries = [
        stmt for stmt in statements if "FROM app_settings WHERE key" in stmt
    ]
    assert len(pause_queries) == 1, pause_queries


def test_find_existing_duplicates_batching_and_is_duplicate_compat(tmp_path):
    db_file = tmp_path / "batch_dedup.db"
    with patch("smm_engine.storage.database.SQLITE_DB_PATH", str(db_file)):
        db = DatabaseManager()
        db.save_news_item("src_a", "1", "Title 1", "https://example.com/1", {})
        db.save_news_item("src_b", "2", "Title 2", "https://example.com/2", {})
        db.save_news_item("src_c", "3", "Title 3", None, {})

        assert db.find_existing_duplicates([]) == (set(), set())

        items = [
            NewsItem(source="src_a", source_id="1", title="T1", url="https://example.com/other"),
            NewsItem(source="src_x", source_id="99", title="T2", url="https://example.com/2"),
            NewsItem(source="src_c", source_id="3", title="T3", url=""),
            NewsItem(source="src_new", source_id="4", title="T4", url="https://example.com/4"),
        ]
        matched_keys, matched_urls = db.find_existing_duplicates(items, batch_size=2)

        assert matched_keys == {("src_a", "1"), ("src_c", "3")}
        assert matched_urls == {"https://example.com/2"}

        # Existing is_duplicate behavior remains unchanged
        assert db.is_duplicate("src_a", "1") is True
        assert db.is_duplicate("src_x", "99", "https://example.com/2") is True
        assert db.is_duplicate("src_new", "4", "https://example.com/4") is False
        db.close_current()


@pytest.mark.parametrize(
    "exc_cls",
    [sqlite3.OperationalError, sqlite3.InterfaceError],
)
def test_database_recovers_from_dropped_connection_once(tmp_path, exc_cls):
    db_file = tmp_path / "recover.db"
    with patch("smm_engine.storage.database.SQLITE_DB_PATH", str(db_file)):
        db = DatabaseManager()
        db.set_setting("is_paused", "true")

        dead_cursor = MagicMock()
        dead_cursor.execute.side_effect = exc_cls("connection dropped")
        dead_raw_conn = MagicMock()
        dead_raw_conn.cursor.return_value = dead_cursor
        dead_proxy = ConnectionProxy(dead_raw_conn)
        _conn_var.set(dead_proxy)

        real_connect = sqlite3.connect
        connect_calls = 0

        def counting_connect(*args, **kwargs):
            nonlocal connect_calls
            connect_calls += 1
            return real_connect(*args, **kwargs)

        with patch(
            "smm_engine.storage.database.sqlite3.connect",
            side_effect=counting_connect,
        ):
            value = db.get_setting("is_paused", "false")

        dead_raw_conn.close.assert_called_once_with()
        assert connect_calls == 1
        assert value == "true"

        # ping() still explicitly runs SELECT 1
        statements: list[str] = []
        conn = db._get_connection()
        conn._conn.set_trace_callback(statements.append)
        try:
            assert db.ping() is True
        finally:
            conn._conn.set_trace_callback(None)
            db.close_current()

        assert statements == ["SELECT 1"]
