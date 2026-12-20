import asyncio
import os
from typing import Any, Callable, TypeVar
from weakref import WeakKeyDictionary

T = TypeVar("T")


def _parse_limit(env_var: str, default: int) -> int:
    raw = os.getenv(env_var)
    if not raw:
        return default
    try:
        value = int(raw)
        return value if value > 0 else default
    except ValueError:
        return default


DEFAULT_DB_MAX_CONCURRENCY = 8
DEFAULT_LLM_MAX_CONCURRENCY = 4
DEFAULT_MEDIA_MAX_CONCURRENCY = 2

# Per-event-loop semaphores so concurrent requests on the main Uvicorn loop are
# bounded without leaking loop-bound state across pytest-asyncio test loops.
_loop_semaphores: "WeakKeyDictionary[asyncio.AbstractEventLoop, dict[str, asyncio.Semaphore]]" = (
    WeakKeyDictionary()
)


def _get_semaphore(pool_name: str, env_var: str, default_limit: int) -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    pools = _loop_semaphores.get(loop)
    if pools is None:
        pools = {}
        _loop_semaphores[loop] = pools

    sem = pools.get(pool_name)
    if sem is None:
        limit = _parse_limit(env_var, default_limit)
        sem = asyncio.Semaphore(limit)
        pools[pool_name] = sem
    return sem


def get_db_semaphore() -> asyncio.Semaphore:
    """Return the bounded concurrency semaphore for database worker calls."""
    return _get_semaphore("db", "DB_MAX_CONCURRENCY", DEFAULT_DB_MAX_CONCURRENCY)


def get_llm_semaphore() -> asyncio.Semaphore:
    """Return the bounded concurrency semaphore for LLM SDK worker calls."""
    return _get_semaphore("llm", "LLM_MAX_CONCURRENCY", DEFAULT_LLM_MAX_CONCURRENCY)


def get_media_semaphore() -> asyncio.Semaphore:
    """Return the bounded concurrency semaphore for Pillow/ffmpeg media work."""
    return _get_semaphore("media", "MEDIA_MAX_CONCURRENCY", DEFAULT_MEDIA_MAX_CONCURRENCY)


async def run_db_blocking(func: Callable[..., T], /, *args: Any, **kwargs: Any) -> T:
    """Execute a synchronous database callable on a bounded worker thread."""
    async with get_db_semaphore():
        return await asyncio.to_thread(func, *args, **kwargs)


async def run_llm_blocking(func: Callable[..., T], /, *args: Any, **kwargs: Any) -> T:
    """Execute a synchronous LLM SDK callable on a bounded worker thread."""
    async with get_llm_semaphore():
        return await asyncio.to_thread(func, *args, **kwargs)


async def run_media_blocking(func: Callable[..., T], /, *args: Any, **kwargs: Any) -> T:
    """Execute synchronous Pillow/image/font work on a bounded worker thread."""
    async with get_media_semaphore():
        return await asyncio.to_thread(func, *args, **kwargs)
