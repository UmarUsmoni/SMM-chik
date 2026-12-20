import difflib
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from smm_engine.analyzers.duplicates import Deduplicator
from smm_engine.pipeline import SMMPipeline
from smm_engine.scrapers.base import NewsItem


def _legacy_normalize(text: str) -> str:
    text = text.lower()
    for char in [
        ".",
        ",",
        "!",
        "?",
        "-",
        "_",
        ":",
        ";",
        "(",
        ")",
        "[",
        "]",
        "'",
        '"',
        "`",
        "🔥",
        "🚀",
    ]:
        text = text.replace(char, " ")
    words = [w.strip() for w in text.split() if w.strip()]
    return " ".join(words)


@pytest.mark.parametrize(
    "raw_text",
    [
        "Breaking: OpenAI Releases GPT-5! 🚀🔥",
        "  [NEW] Python_3.12: `faster` (and cleaner) - 'quotes' \"double\"; test?  ",
        "Привет, мир! Новый релиз v2.0 — 🔥🚀",
        "Multiple\t\tspaces\nand\r\nnewlines...!!!",
        ".,!?-_:;()[]'\"`🔥🚀",
        "",
        "simple lowercase title",
    ],
)
def test_normalize_matches_legacy_implementation(raw_text):
    dedup = Deduplicator()
    assert dedup._normalize(raw_text) == _legacy_normalize(raw_text)


def test_calculate_similarity_backwards_compatibility():
    dedup = Deduplicator(similarity_threshold=0.75)

    assert dedup.calculate_similarity("", "Some Title") == 0.0
    assert dedup.calculate_similarity("Some Title", "") == 0.0
    assert dedup.calculate_similarity(None, "Some Title") == 0.0
    assert dedup.calculate_similarity("Some Title", None) == 0.0
    assert dedup.calculate_similarity("OpenAI Releases GPT-5! 🚀", "openai releases gpt 5") == 1.0
    assert dedup.calculate_similarity("Python 3.12 released", "Rust compiler update") < 0.75


def test_prepare_recent_items_skips_empty_and_none_titles():
    dedup = Deduplicator()
    recent = [
        {"title": "First Article! 🚀", "url": "https://example.com/1"},
        {"title": "", "url": "https://example.com/empty"},
        {"title": None, "url": "https://example.com/none"},
        {"url": "https://example.com/missing"},
        {"title": "Second-Article (v2)", "url": "https://example.com/2"},
    ]

    prepared = dedup.prepare_recent_items(recent)

    assert len(prepared) == 2
    assert prepared[0] == ("first article", recent[0])
    assert prepared[1] == ("second article v2", recent[4])


def test_find_duplicate_handles_empty_and_none_titles():
    dedup = Deduplicator(similarity_threshold=0.75)
    recent = [
        {"title": "", "url": "https://example.com/empty"},
        {"title": None, "url": "https://example.com/none"},
        {"title": "Existing AI News", "url": "https://example.com/1"},
    ]
    prepared = dedup.prepare_recent_items(recent)

    with patch.object(dedup, "_normalize", wraps=dedup._normalize) as spy_norm:
        assert dedup.find_duplicate("", recent) is None
        assert dedup.find_duplicate(None, recent) is None
        assert dedup.find_duplicate("", prepared_recent_items=prepared) is None
        assert dedup.find_duplicate(None, prepared_recent_items=prepared) is None
        assert spy_norm.call_count == 0

    # Empty prepared list should not fall back to recent_items
    assert dedup.find_duplicate("Existing AI News", recent, prepared_recent_items=[]) is None


def test_find_duplicate_direct_and_prepared_parity():
    dedup = Deduplicator(similarity_threshold=0.75)
    recent = [
        {"title": "OpenAI launches new reasoning model o3-mini 🚀", "url": "https://example.com/1"},
        {"title": "Linux Kernel 6.14 Brings Major Scheduler Improvements", "url": "https://example.com/2"},
    ]
    prepared = dedup.prepare_recent_items(recent)

    candidate_dup = "OpenAI launches new reasoning model o3 mini!"
    candidate_unique = "NVIDIA announces next-gen Blackwell workstation GPUs"

    assert dedup.find_duplicate(candidate_dup, recent) == recent[0]
    assert dedup.find_duplicate(candidate_dup, prepared_recent_items=prepared) == recent[0]
    assert dedup.find_duplicate(candidate_unique, recent) is None
    assert dedup.find_duplicate(candidate_unique, prepared_recent_items=prepared) is None


def test_find_duplicate_prunes_ratio_via_upper_bounds():
    dedup = Deduplicator(similarity_threshold=0.75)
    recent = [
        # Very different length -> pruned by real_quick_ratio()
        {"title": "Short", "url": "https://example.com/1"},
        # Similar length, disjoint characters -> passes real_quick_ratio(), pruned by quick_ratio()
        {"title": "zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz", "url": "https://example.com/2"},
        # Near match -> passes both upper bounds, evaluates ratio()
        {"title": "OpenAI launches new reasoning model o3 mini", "url": "https://example.com/3"},
    ]
    prepared = dedup.prepare_recent_items(recent)

    ratio_calls = 0
    real_quick_calls = 0
    quick_calls = 0

    class SpySequenceMatcher(difflib.SequenceMatcher):
        def real_quick_ratio(self):
            nonlocal real_quick_calls
            real_quick_calls += 1
            return super().real_quick_ratio()

        def quick_ratio(self):
            nonlocal quick_calls
            quick_calls += 1
            return super().quick_ratio()

        def ratio(self):
            nonlocal ratio_calls
            ratio_calls += 1
            return super().ratio()

    with patch("smm_engine.analyzers.duplicates.difflib.SequenceMatcher", SpySequenceMatcher):
        match = dedup.find_duplicate(
            "OpenAI launches new reasoning model o3-mini!",
            prepared_recent_items=prepared,
        )

    assert match == recent[2]
    assert real_quick_calls == 3
    assert quick_calls == 2  # Item 0 pruned by real_quick_ratio
    assert ratio_calls == 1  # Item 1 pruned by quick_ratio; only item 2 calls ratio()


def test_find_duplicate_borderline_threshold_equivalence():
    dedup = Deduplicator(similarity_threshold=0.75)

    # Exact 0.75 ratio: 6 matching chars out of 8 total length each -> 2*6/(8+8) = 0.75
    borderline_hit = {"title": "abcdef12", "url": "https://example.com/hit"}
    # Just below 0.75 ratio: 5 matching chars out of 8 -> 2*5/(8+8) = 0.625
    borderline_miss = {"title": "abcde129", "url": "https://example.com/miss"}
    # Realistic borderline news titles near 0.75
    realistic_recent = {
        "title": "Google announces Gemini 2.5 Pro with faster coding benchmarks",
        "url": "https://example.com/gemini",
    }

    assert dedup.calculate_similarity("abcdef34", borderline_hit["title"]) == pytest.approx(0.75)
    assert dedup.find_duplicate("abcdef34", [borderline_hit]) == borderline_hit

    assert dedup.calculate_similarity("abcdef34", borderline_miss["title"]) < 0.75
    assert dedup.find_duplicate("abcdef34", [borderline_miss]) is None

    candidate_near = "Google announces Gemini 2.5 Pro with new coding updates"
    sim_direct = dedup.calculate_similarity(candidate_near, realistic_recent["title"])
    found = dedup.find_duplicate(candidate_near, [realistic_recent])
    assert (found is not None) == (sim_direct >= 0.75)


def test_normalize_call_count_is_linear_with_prepared_items():
    dedup = Deduplicator(similarity_threshold=0.75)
    n_recent = 150
    n_candidates = 50
    recent = [
        {"title": f"Breaking AI News #{i}: New LLM Model v{i}.0 Released 🚀", "url": f"https://example.com/r/{i}"}
        for i in range(n_recent)
    ]
    candidates = [
        f"Tech Update #{j}: Open Source GPU Compiler {j} Benchmark 🔥"
        for j in range(n_candidates)
    ]

    with patch.object(dedup, "_normalize", wraps=dedup._normalize) as spy_norm:
        prepared = dedup.prepare_recent_items(recent)
        for title in candidates:
            assert dedup.find_duplicate(title, prepared_recent_items=prepared) is None

    # Exactly N_recent + N_candidates normalizations instead of 2 * N_recent * N_candidates (15,000)
    assert spy_norm.call_count == n_recent + n_candidates


@pytest.mark.asyncio
async def test_pipeline_prenormalizes_recent_items_and_deduplicates_within_run(tmp_path):
    db_file = tmp_path / "test_dedup_pipeline.db"
    mock_scraped = [
        NewsItem(
            source="hackernews",
            source_id="hn_dup_db",
            title="Existing Story Title: Breaking Update! 🚀",
            url="https://hn.com/dup-db",
        ),
        NewsItem(
            source="hackernews",
            source_id="hn_new_1",
            title="Unique Quantum Computing Breakthrough Announced Today",
            url="https://hn.com/new-1",
        ),
        NewsItem(
            source="devto",
            source_id="dev_dup_same_run",
            title="Unique Quantum Computing Breakthrough Announced Today! 🔥",
            url="https://dev.to/dup-same-run",
        ),
    ]

    with patch("smm_engine.storage.database.SQLITE_DB_PATH", str(db_file)), \
         patch("smm_engine.pipeline.run_all_scrapers", new_callable=AsyncMock) as mock_run_scrapers, \
         patch("smm_engine.pipeline.NewsScorer") as mock_scorer_class, \
         patch("smm_engine.pipeline.ContentAdapter") as mock_adapter_class, \
         patch("smm_engine.pipeline.TelegramPublisher") as mock_publisher_class:

        mock_run_scrapers.return_value = mock_scraped
        mock_scorer_class.return_value.score_item = AsyncMock(
            return_value={"total": 50, "reason": "Low score"}
        )
        mock_adapter_class.return_value.adapt_news = AsyncMock(return_value=None)
        mock_publisher_class.return_value.publish_post_with_cover = AsyncMock(return_value=True)

        pipeline = SMMPipeline()
        # Seed 5 recent items in DB
        pipeline.db.save_news_item(
            "seed", "s0", "Existing Story Title - Breaking Update", "https://seed.com/0", {}
        )
        for i in range(1, 5):
            pipeline.db.save_news_item(
                "seed", f"s{i}", f"Older Unrelated Tech Story Number {i}", f"https://seed.com/{i}", {}
            )

        with patch.object(
            pipeline.deduplicator, "_normalize", wraps=pipeline.deduplicator._normalize
        ) as spy_norm:
            summary = await pipeline.run()

    assert summary["scraped"] == 3
    assert summary["duplicates"] == 2  # 1 against DB recent item + 1 against newly scored item
    assert summary["processed"] == 1
    # 5 DB recent items + 3 scraped candidates + 1 appended newly processed item = 9 normalizations
    assert spy_norm.call_count == 9
