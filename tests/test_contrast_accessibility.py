import os
import re
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from bot.app import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def setup_test_db(tmp_path):
    """Use an isolated SQLite database for every test."""
    db_file = tmp_path / "test_contrast.db"
    with patch("smm_engine.storage.database.SQLITE_DB_PATH", str(db_file)):
        import bot.app

        bot.app.db = bot.app.DatabaseManager()
        yield str(db_file)


def _parse_hex(color: str) -> tuple[int, int, int]:
    color = color.strip().lstrip("#")
    if len(color) == 3:
        color = "".join(ch * 2 for ch in color)
    return int(color[0:2], 16), int(color[2:4], 16), int(color[4:6], 16)


def _parse_rgba(color: str) -> tuple[int, int, int, float]:
    match = re.fullmatch(
        r"rgba\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*([0-9.]+)\s*\)",
        color.strip(),
    )
    if not match:
        raise ValueError(f"Unsupported rgba color: {color}")
    return (
        int(match.group(1)),
        int(match.group(2)),
        int(match.group(3)),
        float(match.group(4)),
    )


def _composite(fg_rgba: tuple[int, int, int, float], bg_rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    fr, fg, fb, alpha = fg_rgba
    br, bg, bb = bg_rgb
    return (
        round(fr * alpha + br * (1.0 - alpha)),
        round(fg * alpha + bg * (1.0 - alpha)),
        round(fb * alpha + bb * (1.0 - alpha)),
    )


def _relative_luminance(rgb: tuple[int, int, int]) -> float:
    def channel(value: int) -> float:
        s = value / 255.0
        return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4

    r, g, b = rgb
    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)


def _contrast_ratio(fg: tuple[int, int, int], bg: tuple[int, int, int]) -> float:
    l1 = _relative_luminance(fg)
    l2 = _relative_luminance(bg)
    lighter, darker = max(l1, l2), min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)


def _extract_css_tokens(html: str) -> dict[str, str]:
    tokens: dict[str, str] = {}
    for name, value in re.findall(r"(--[a-z0-9-]+)\s*:\s*([^;]+);", html):
        tokens[name.strip()] = value.strip()
    return tokens


def _seed_dashboard_items():
    import bot.app

    pending_id = bot.app.db.save_news_item(
        "TechCrunch",
        "pending-1",
        "Pending Gaming Post",
        "https://example.com/pending",
        {},
    )
    bot.app.db.update_scoring(pending_id, 78, "Good relevance", status="pending_review")
    bot.app.db.save_adapted_content(
        pending_id,
        "Адаптированный заголовок",
        "Краткий текст поста для модерации.",
        status="pending_review",
    )

    rejected_id = bot.app.db.save_news_item(
        "GameSpot",
        "rejected-1",
        "Rejected Off-topic Post",
        "https://example.com/rejected",
        {},
    )
    bot.app.db.update_scoring(rejected_id, 42, "Низкая релевантность", status="rejected")


def test_dashboard_and_503_share_theme_tokens_and_forced_colors():
    _seed_dashboard_items()

    dashboard_resp = client.get("/")
    assert dashboard_resp.status_code == 200

    with patch("bot.app.db.get_stats", side_effect=RuntimeError("db down")):
        error_resp = client.get("/")
    assert error_resp.status_code == 503

    required_tokens = [
        "--bg-color",
        "--panel-bg",
        "--btn-text-on-fill",
        "--btn-force-start",
        "--btn-force-end",
        "--btn-force-bg",
        "--btn-approve-hover-bg",
        "--btn-reject-hover-bg",
        "--archived-surface-bg",
        "--archived-text",
        "--archived-score-bg",
        "--archived-score-text",
        "--slider-track-bg",
        "--slider-track-border",
        "--slider-knob-bg",
        "--slider-checked-bg",
        "--slider-checked-border",
        "--slider-checked-knob-bg",
    ]

    dash_tokens = _extract_css_tokens(dashboard_resp.text)
    err_tokens = _extract_css_tokens(error_resp.text)

    for token in required_tokens:
        assert token in dash_tokens, f"Missing {token} in dashboard HTML"
        assert token in err_tokens, f"Missing {token} in 503 HTML"
        assert dash_tokens[token] == err_tokens[token], f"Token mismatch for {token}"

    for html in (dashboard_resp.text, error_resp.text):
        assert "@media (forced-colors: active)" in html
        assert "ButtonText" in html
        assert "Highlight" in html
        assert "Canvas" in html


def test_503_handler_uses_template_and_has_minimal_inline_fallback():
    with patch("bot.app.db.get_stats", side_effect=RuntimeError("db down")):
        resp = client.get("/")
    assert resp.status_code == 503
    assert 'class="btn-reload"' in resp.text
    assert "--btn-force-bg" in resp.text

    with (
        patch("bot.app.db.get_stats", side_effect=RuntimeError("db down")),
        patch("bot.app.templates.TemplateResponse", side_effect=RuntimeError("template missing")),
    ):
        fallback_resp = client.get("/")

    assert fallback_resp.status_code == 503
    assert "База данных временно недоступна" in fallback_resp.text
    assert "#c2410c" in fallback_resp.text
    assert "#9a3412" in fallback_resp.text
    assert "template missing" not in fallback_resp.text


def test_archived_items_use_semantic_class_without_inline_opacity():
    _seed_dashboard_items()

    resp = client.get("/")
    assert resp.status_code == 200

    archive_match = re.search(
        r'<div id="archive-content".*?</div>\s*</section>',
        resp.text,
        re.DOTALL,
    )
    assert archive_match is not None
    archive_html = archive_match.group(0)

    assert "queue-item--archived" in archive_html
    assert "opacity:" not in archive_html
    assert "opacity :" not in archive_html


def test_wcag_22_contrast_ratios_from_rendered_tokens():
    _seed_dashboard_items()
    resp = client.get("/")
    assert resp.status_code == 200

    tokens = _extract_css_tokens(resp.text)
    white = _parse_hex(tokens["--btn-text-on-fill"])

    # SC 1.4.3 (>= 4.5:1) for primary CTA / 503 reload button gradient stops
    force_start = _parse_hex(tokens["--btn-force-start"])
    force_end = _parse_hex(tokens["--btn-force-end"])
    assert _contrast_ratio(white, force_start) >= 4.5
    assert _contrast_ratio(white, force_end) >= 4.5

    # SC 1.4.3 (>= 4.5:1) for moderation button hover states
    approve_hover = _parse_hex(tokens["--btn-approve-hover-bg"])
    reject_hover = _parse_hex(tokens["--btn-reject-hover-bg"])
    assert _contrast_ratio(white, approve_hover) >= 4.5
    assert _contrast_ratio(white, reject_hover) >= 4.5

    # SC 1.4.3 (>= 4.5:1) for archived item title, metadata, and score badge
    archived_surface = _parse_hex(tokens["--archived-surface-bg"])
    archived_text = _parse_hex(tokens["--archived-text"])
    archived_score_text = _parse_hex(tokens["--archived-score-text"])
    archived_score_bg = _composite(_parse_rgba(tokens["--archived-score-bg"]), archived_surface)
    assert _contrast_ratio(archived_text, archived_surface) >= 4.5
    assert _contrast_ratio(archived_score_text, archived_score_bg) >= 4.5

    # SC 1.4.11 (>= 3.0:1) for .slider toggle states against effective --panel-bg
    page_bg = _parse_hex(tokens["--bg-color"])
    effective_panel_bg = _composite(_parse_rgba(tokens["--panel-bg"]), page_bg)

    slider_track = _parse_hex(tokens["--slider-track-bg"])
    slider_border = _parse_hex(tokens["--slider-track-border"])
    slider_knob = _parse_hex(tokens["--slider-knob-bg"])
    assert _contrast_ratio(slider_border, effective_panel_bg) >= 3.0
    assert _contrast_ratio(slider_knob, slider_track) >= 3.0

    slider_checked_bg = _parse_hex(tokens["--slider-checked-bg"])
    slider_checked_border = _parse_hex(tokens["--slider-checked-border"])
    slider_checked_knob = _parse_hex(tokens["--slider-checked-knob-bg"])
    assert _contrast_ratio(slider_checked_bg, effective_panel_bg) >= 3.0
    assert _contrast_ratio(slider_checked_border, effective_panel_bg) >= 3.0
    assert _contrast_ratio(slider_checked_knob, slider_checked_bg) >= 3.0


def test_axe_core_color_contrast_when_browser_available():
    """Run axe-core color-contrast audit on rendered dashboard and 503 pages when Playwright and axe-core are available."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        pytest.skip("Playwright is not installed in this environment")

    axe_candidates = [
        os.getenv("AXE_CORE_PATH", ""),
        "/tmp/axe-verify/node_modules/axe-core/axe.min.js",
    ]
    axe_path = next((Path(p) for p in axe_candidates if p and Path(p).is_file()), None)
    if axe_path is None:
        pytest.skip("axe-core script not available (set AXE_CORE_PATH to enable)")

    _seed_dashboard_items()
    dashboard_html = client.get("/").text
    with patch("bot.app.db.get_stats", side_effect=RuntimeError("db down")):
        error_html = client.get("/").text

    axe_source = axe_path.read_text(encoding="utf-8")

    launch_kwargs = {"headless": True, "args": ["--no-sandbox"]}
    chrome_path = next(
        (
            candidate
            for candidate in (
                os.getenv("CHROME_BIN", ""),
                "/usr/bin/google-chrome",
                "/usr/bin/chromium",
                "/usr/bin/chromium-browser",
            )
            if candidate and Path(candidate).is_file()
        ),
        None,
    )
    if chrome_path:
        launch_kwargs["executable_path"] = chrome_path

    with sync_playwright() as p:
        browser = p.chromium.launch(**launch_kwargs)
        try:
            # 1. Dashboard with expanded archive and resting states
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.route("**://fonts.googleapis.com/**", lambda route: route.abort())
            page.route("**://fonts.gstatic.com/**", lambda route: route.abort())
            page.route("**://cdn.jsdelivr.net/**", lambda route: route.abort())
            page.set_content(dashboard_html, wait_until="domcontentloaded")
            page.click("button.archive-toggle")
            page.add_script_tag(content=axe_source)
            dash_results = page.evaluate(
                """async () => {
                    const res = await axe.run(document, { runOnly: ['color-contrast'] });
                    return res.violations;
                }"""
            )
            assert dash_results == [], f"Dashboard axe-core contrast violations: {dash_results}"

            # 2. Hover states for .btn-approve and .btn-reject
            for selector in (".btn-approve", ".btn-reject"):
                page.hover(selector)
                hover_results = page.evaluate(
                    """async (sel) => {
                        const res = await axe.run(sel, { runOnly: ['color-contrast'] });
                        return res.violations;
                    }""",
                    selector,
                )
                assert hover_results == [], f"Hover contrast violations for {selector}: {hover_results}"

            # 3. 503 page
            page_503 = browser.new_page(viewport={"width": 1280, "height": 720})
            page_503.set_content(error_html, wait_until="domcontentloaded")
            page_503.add_script_tag(content=axe_source)
            err_results = page_503.evaluate(
                """async () => {
                    const res = await axe.run(document, { runOnly: ['color-contrast'] });
                    return res.violations;
                }"""
            )
            assert err_results == [], f"503 page axe-core contrast violations: {err_results}"
        finally:
            browser.close()
