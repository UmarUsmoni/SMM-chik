import ast
import asyncio
import pathlib
import sqlite3
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from smm_engine.media.image_handler import ImageGenerator
from smm_engine.media.video_generator import VideoGenerator
from smm_engine.publishers.telegram_pub import TelegramPublisher
from smm_engine.storage.database import DatabaseManager
from smm_engine.utils import async_offload
from smm_engine.utils.async_offload import (
    run_db_blocking,
    run_llm_blocking,
    run_media_blocking,
)
from smm_engine.utils.gemini_helper import generate_content_with_retry


async def _measure_loop_lag(stop_event: asyncio.Event, interval: float = 0.005) -> float:
    """Measure maximum event-loop scheduling lag in milliseconds while stop_event is unset."""
    max_lag_ms = 0.0
    while not stop_event.is_set():
        expected = time.perf_counter() + interval
        await asyncio.sleep(interval)
        lag_ms = max(0.0, (time.perf_counter() - expected) * 1000.0)
        if lag_ms > max_lag_ms:
            max_lag_ms = lag_ms
    return max_lag_ms


@pytest.mark.asyncio
async def test_event_loop_lag_stays_below_50ms_during_slow_db_gemini_pillow_and_ffmpeg(tmp_path):
    """Regression test: slow DB, Gemini, Pillow, and ffmpeg calls must not block the event loop."""
    import bot.app

    def slow_ping():
        time.sleep(0.18)
        return True

    def slow_generate_content(*args, **kwargs):
        time.sleep(0.18)
        return SimpleNamespace(text="Offloaded Gemini response")

    def slow_create_cover(self, title, bg_path=None, vertical=False):
        time.sleep(0.18)
        out = tmp_path / "cover.jpg"
        out.write_bytes(b"fake-jpg")
        return out

    mock_model = MagicMock()
    mock_model.generate_content.side_effect = slow_generate_content

    pub = TelegramPublisher()
    pub._extract_og_image = AsyncMock(return_value=None)
    pub._generate_visual_prompt = AsyncMock(return_value="cyberpunk")
    pub._generate_cover_title = AsyncMock(return_value="COVER TITLE")
    pub.publish_photo = AsyncMock(return_value=True)

    video_gen = VideoGenerator()

    async def run_slow_subprocess():
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            "import time; time.sleep(0.18)",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        await proc.communicate()
        return proc.returncode == 0

    stop_probe = asyncio.Event()
    probe_task = asyncio.create_task(_measure_loop_lag(stop_probe, interval=0.005))

    try:
        with patch.object(bot.app.db, "ping", side_effect=slow_ping), patch(
            "google.generativeai.GenerativeModel", return_value=mock_model
        ), patch("smm_engine.media.image_handler.BASE_DIR", tmp_path), patch.object(
            ImageGenerator, "generate_ai_background", new=AsyncMock(return_value=None)
        ), patch.object(
            ImageGenerator, "create_cover", new=slow_create_cover
        ):
            results = await asyncio.gather(
                bot.app.readiness_check(),
                generate_content_with_retry("test prompt", initial_model="gemini-2.0-flash"),
                pub.publish_post_with_cover("Title", "Body"),
                run_slow_subprocess(),
            )
    finally:
        stop_probe.set()
        max_lag_ms = await probe_task

    assert results[0]["status"] == "ready"
    assert results[1] == "Offloaded Gemini response"
    assert results[2] is True
    assert results[3] is True
    assert max_lag_ms < 50.0, f"Event loop blocked for {max_lag_ms:.2f}ms (limit 50ms)"
    assert video_gen is not None


@pytest.mark.asyncio
async def test_concurrent_sqlite_operations_have_no_thread_errors_or_leaks(tmp_path):
    """Concurrent SQLite operations across worker threads must not hit thread-affinity errors or leak connections."""
    db_file = tmp_path / "concurrent_sqlite.db"
    opened_connections = []
    conn_lock = threading.Lock()
    real_connect = sqlite3.connect

    class TrackingSQLiteConnection(sqlite3.Connection):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.is_closed = False

        def close(self):
            self.is_closed = True
            super().close()

    def tracking_connect(*args, **kwargs):
        conn = real_connect(*args, factory=TrackingSQLiteConnection, **kwargs)
        with conn_lock:
            opened_connections.append(conn)
        return conn

    with patch("smm_engine.storage.database.SQLITE_DB_PATH", str(db_file)), patch(
        "smm_engine.storage.database.DATABASE_URL", ""
    ), patch("smm_engine.storage.database.sqlite3.connect", side_effect=tracking_connect):
        db = DatabaseManager()

        async def worker(idx: int):
            item_id = await run_db_blocking(
                db.save_news_item,
                "src",
                f"id-{idx}",
                f"Title {idx}",
                f"https://example.com/{idx}",
                {"idx": idx},
            )
            await run_db_blocking(db.update_scoring, item_id, 80 + (idx % 10), "ok", status="parsed")
            fetched = await run_db_blocking(db.get_by_id, item_id)
            assert fetched is not None
            assert fetched["title"] == f"Title {idx}"
            return item_id

        ids = await asyncio.gather(*(worker(i) for i in range(16)))
        stats = await run_db_blocking(db.get_stats)

    assert len(set(ids)) == 16
    assert stats["parsed"] == 16
    assert opened_connections
    assert all(conn.is_closed for conn in opened_connections)


@pytest.mark.asyncio
async def test_concurrent_postgres_mode_uses_thread_safe_autocommit_connections():
    """Concurrent PostgreSQL mode must set autocommit=True, avoid cross-thread sharing, and close every connection."""
    created_connections = []
    lock = threading.Lock()

    class FakePGCursor:
        def __init__(self, owner_thread):
            self.owner_thread = owner_thread
            self.description = [("val",)]
            self.rowcount = 1
            self.closed = False

        def execute(self, sql, params=None):
            assert threading.get_ident() == self.owner_thread

        def fetchone(self):
            assert threading.get_ident() == self.owner_thread
            return (1,)

        def fetchall(self):
            assert threading.get_ident() == self.owner_thread
            return []

        def close(self):
            self.closed = True

    class FakePGConnection:
        def __init__(self):
            self.owner_thread = threading.get_ident()
            self.autocommit = False
            self.closed = False

        def cursor(self):
            assert threading.get_ident() == self.owner_thread
            return FakePGCursor(self.owner_thread)

        def commit(self):
            assert threading.get_ident() == self.owner_thread

        def close(self):
            assert threading.get_ident() == self.owner_thread
            self.closed = True

    def fake_connect(dsn):
        conn = FakePGConnection()
        with lock:
            created_connections.append(conn)
        return conn

    fake_psycopg2 = SimpleNamespace(connect=fake_connect)
    test_dsn = "postgresql://user:pass@aws-0-eu-central-1.pooler.supabase.com:6543/postgres"

    with patch("smm_engine.storage.database.DATABASE_URL", test_dsn), patch.dict(
        sys.modules, {"psycopg2": fake_psycopg2}
    ):
        DatabaseManager._initialized_dbs.discard(test_dsn)
        db = DatabaseManager()
        assert db.use_postgres is True
        results = await asyncio.gather(*(run_db_blocking(db.ping) for _ in range(12)))
        DatabaseManager._initialized_dbs.discard(test_dsn)

    assert all(results)
    assert len(created_connections) == 12
    assert all(conn.autocommit is True for conn in created_connections)
    assert all(conn.closed is True for conn in created_connections)


@pytest.mark.asyncio
async def test_bounded_concurrency_limits_db_llm_and_media_pools(monkeypatch):
    """Semaphores must cap simultaneous worker executions per workload category."""
    monkeypatch.setenv("DB_MAX_CONCURRENCY", "2")
    monkeypatch.setenv("LLM_MAX_CONCURRENCY", "2")
    monkeypatch.setenv("MEDIA_MAX_CONCURRENCY", "1")
    async_offload._loop_semaphores.clear()

    async def check_pool(runner, expected_cap: int, total_tasks: int):
        active = 0
        peak = 0
        guard = threading.Lock()

        def work():
            nonlocal active, peak
            with guard:
                active += 1
                peak = max(peak, active)
            time.sleep(0.03)
            with guard:
                active -= 1
            return True

        res = await asyncio.gather(*(runner(work) for _ in range(total_tasks)))
        assert all(res)
        assert peak <= expected_cap

    await check_pool(run_db_blocking, 2, 6)
    await check_pool(run_llm_blocking, 2, 6)
    await check_pool(run_media_blocking, 1, 4)


@pytest.mark.asyncio
async def test_video_generator_run_ffmpeg_uses_async_subprocess(tmp_path):
    """VideoGenerator._run_ffmpeg must use asyncio.create_subprocess_exec and await communicate()."""
    with patch("smm_engine.media.video_generator.BASE_DIR", tmp_path), patch(
        "smm_engine.media.image_handler.BASE_DIR", tmp_path
    ):
        vg = VideoGenerator()

    fake_proc = MagicMock()
    fake_proc.returncode = 0
    fake_proc.communicate = AsyncMock(return_value=(b"", b""))

    slides = [tmp_path / "f0.jpg", tmp_path / "f1.jpg"]
    out = tmp_path / "out.mp4"

    with patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=fake_proc)) as mock_exec:
        ok = await vg._run_ffmpeg(slides, out)

    assert ok is True
    mock_exec.assert_awaited_once()
    fake_proc.communicate.assert_awaited_once()

    fake_proc.returncode = 1
    fake_proc.communicate = AsyncMock(return_value=(b"", b"ffmpeg failure"))
    with patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=fake_proc)):
        ok = await vg._run_ffmpeg(slides, out)
    assert ok is False

    with patch("asyncio.create_subprocess_exec", new=AsyncMock(side_effect=FileNotFoundError)):
        ok = await vg._run_ffmpeg(slides, out)
    assert ok is False


def test_image_generator_caches_font_and_theme_without_leaking_mutations(tmp_path):
    """ImageGenerator caches validated font/theme paths while isolating per-instance state."""
    themes_dir = tmp_path / "themes"
    themes_dir.mkdir()
    theme_file = themes_dir / "default.yaml"
    theme_file.write_text("name: TestTheme\ncolors:\n  text_primary: [255, 255, 255, 255]\n", encoding="utf-8")

    with patch("smm_engine.media.image_handler.BASE_DIR", tmp_path), patch(
        "smm_engine.config.BRANDING_THEME", "default"
    ):
        gen1 = ImageGenerator()
        gen2 = ImageGenerator()

    assert gen1.artifact_prefix != gen2.artifact_prefix
    assert gen1.font_path == gen2.font_path
    gen1.theme["colors"]["text_primary"] = [0, 0, 0, 255]
    assert gen2.theme["colors"]["text_primary"] == [255, 255, 255, 255]


def test_static_ast_audit_reports_zero_unoffloaded_blocking_calls_in_async_functions():
    """No direct synchronous DB, Gemini SDK, Pillow, or subprocess.run calls inside async def."""
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    db_methods = {
        "ping",
        "acquire_lease",
        "release_lease",
        "get_setting",
        "set_setting",
        "clear_all_news",
        "is_duplicate",
        "save_news_item",
        "update_scoring",
        "save_adapted_content",
        "save_media_info",
        "mark_published",
        "get_queue",
        "get_by_id",
        "get_recent_items",
        "get_publication_stats",
        "get_stats",
        "close_current",
    }
    blocking_attrs = db_methods | {
        "generate_content",
        "list_models",
        "create_cover",
        "create_slide",
    }
    blocking_names = {
        "ImageGenerator",
        "subprocess.run",
        "is_authorized_telegram_chat",
        "Image.open",
        "httpx.get",
        "httpx.post",
        "feedparser.parse",
        "time.sleep",
    }

    violations = []
    for folder in ("bot", "smm_engine"):
        for py_file in sorted((repo_root / folder).rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.AsyncFunctionDef):
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Call):
                            func = sub.func
                            full_name = None
                            attr = None
                            if isinstance(func, ast.Attribute):
                                attr = func.attr
                                if isinstance(func.value, ast.Name):
                                    full_name = f"{func.value.id}.{func.attr}"
                                elif isinstance(func.value, ast.Attribute):
                                    full_name = f"{func.value.attr}.{func.attr}"
                            elif isinstance(func, ast.Name):
                                full_name = func.id

                            if attr in blocking_attrs or full_name in blocking_names:
                                violations.append(
                                    f"{py_file.relative_to(repo_root)}:{sub.lineno} "
                                    f"in async {node.name}(): {full_name or attr}"
                                )

    assert violations == [], "Found unoffloaded blocking calls:\n" + "\n".join(violations)
