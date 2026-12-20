import logging
import os
import uuid
from typing import Any, Dict

from smm_engine.config import SOURCES_CONFIG, AUTO_PUBLISH_THRESHOLD, QUEUE_THRESHOLD
from smm_engine.storage.database import DatabaseManager
from smm_engine.scrapers.base import NewsItem
from smm_engine.scrapers import run_all_scrapers
from smm_engine.analyzers.scorer import NewsScorer
from smm_engine.analyzers.duplicates import Deduplicator
from smm_engine.content.adapter import ContentAdapter
from smm_engine.publishers.telegram_pub import TelegramPublisher
from smm_engine.publishers.threads_pub import ThreadsPublisher
from smm_engine.utils.async_offload import run_db_blocking

logger = logging.getLogger(__name__)

PIPELINE_LEASE_NAME = "smm_pipeline"
PIPELINE_LEASE_TTL_SECONDS = 30 * 60

class SMMPipeline:
    def __init__(self):
        self.db = DatabaseManager()
        self.scorer = NewsScorer()
        self.deduplicator = Deduplicator(similarity_threshold=0.75)
        self.adapter = ContentAdapter()
        self.publisher = TelegramPublisher()
        self.threads_pub = ThreadsPublisher()

    async def run(self) -> Dict[str, Any]:
        """Run at most one pipeline process against the shared database."""
        lease_owner = uuid.uuid4().hex
        if not await run_db_blocking(
            self.db.acquire_lease,
            PIPELINE_LEASE_NAME,
            lease_owner,
            PIPELINE_LEASE_TTL_SECONDS,
        ):
            logger.info("Another process holds the pipeline lease; skipping this run")
            return {
                "scraped": 0,
                "duplicates": 0,
                "processed": 0,
                "queued": 0,
                "published": 0,
                "errors": 0,
                "skipped": "already_running",
            }

        try:
            return await self._run_once()
        finally:
            try:
                await run_db_blocking(self.db.release_lease, PIPELINE_LEASE_NAME, lease_owner)
            except Exception as exc:
                logger.error(
                    "Failed to release the pipeline lease (%s); it will expire automatically",
                    type(exc).__name__,
                )

    async def _run_once(self) -> Dict[str, Any]:
        """Runs one full cycle of the SMM pipeline"""
        logger.info("Starting SMM pipeline run...")
        
        summary = {
            "scraped": 0,
            "duplicates": 0,
            "processed": 0,
            "queued": 0,
            "published": 0,
            "errors": 0
        }

        # 1. Scrape all sources
        try:
            scraped_items = await run_all_scrapers(SOURCES_CONFIG)
            summary["scraped"] = len(scraped_items)
        except Exception as e:
            logger.error(f"Error during scraping phase: {e}")
            summary["errors"] += 1
            return summary

        # 2. Load recent items for fuzzy deduplication
        try:
            recent_items = await run_db_blocking(self.db.get_recent_items, limit=150)
        except Exception as e:
            logger.error(f"Error loading recent items: {e}")
            recent_items = []

        new_items_processed = []
        scored_count = 0
        max_scores_per_run = 5  # Hard limit to prevent rate limits and save API quota

        # 3. Filter and score items
        for item in scraped_items:
            try:
                # A. Exact duplicate check
                if await run_db_blocking(self.db.is_duplicate, item.source, item.source_id, item.url):
                    summary["duplicates"] += 1
                    continue

                # B. Fuzzy title duplicate check
                duplicate_found = self.deduplicator.find_duplicate(item.title, recent_items)
                if duplicate_found:
                    summary["duplicates"] += 1
                    # Save to DB as duplicate/rejected directly to prevent re-processing
                    await run_db_blocking(
                        self.db.save_news_item,
                        item.source,
                        item.source_id,
                        item.title,
                        item.url,
                        item.raw_data,
                    )
                    continue

                # C. Hard limit on new items scored per run
                if scored_count >= max_scores_per_run:
                    logger.info(f"Reached max_scores_per_run ({max_scores_per_run}). Skipping remaining new items for this run.")
                    break  # Stop processing further new items to protect API quota

                # D. Save news item to DB
                item_id = await run_db_blocking(
                    self.db.save_news_item,
                    item.source,
                    item.source_id,
                    item.title,
                    item.url,
                    item.raw_data,
                )
                if not item_id:
                    continue

                # E. Score the news item using Gemini
                score_res = await self.scorer.score_item(item)
                score = score_res.get("total", 0)
                reason = score_res.get("reason", "No reason provided")
                
                # F. Update scoring in database
                await run_db_blocking(self.db.update_scoring, item_id, score, reason, status='parsed')
                
                # Retrieve full saved object to keep track
                db_item = await run_db_blocking(self.db.get_by_id, item_id)
                new_items_processed.append(db_item)
                summary["processed"] += 1
                scored_count += 1
                
                # Update recent items for subsequent comparisons in the same loop
                recent_items.append({"title": item.title, "url": item.url})
                
            except Exception as e:
                logger.error(f"Error processing item '{item.title}': {e}")
                summary["errors"] += 1

        # 4. Content Adaptation & Publishing Decision
        # Check all un-published items in database to find the best candidate
        # This includes items parsed during this run AND previously queued/parsed but not published
        try:
            # Get parsed items from DB and newly processed items, removing duplicates by ID
            parsed_items = await run_db_blocking(self.db.get_queue, status='parsed', limit=30)
            seen_ids = set()
            all_candidates = []
            for item in (parsed_items + new_items_processed):
                if not item:
                    continue
                item_id = item.get("id")
                if item_id and item_id not in seen_ids:
                    seen_ids.add(item_id)
                    all_candidates.append(item)
            
            # Sort candidates by score descending
            all_candidates = sorted(all_candidates, key=lambda x: x.get("score", 0), reverse=True)
            
            if not all_candidates:
                logger.info("No candidates for publication or review in this run.")
                return summary

            adapted_count = 0
            max_adaptations_per_run = 1  # Only adapt 1 post per run to stay within free quota
            published_any = False
 
            # Process candidates according to threshold
            for candidate in all_candidates:
                score = candidate.get("score", 0)
                item_id = candidate.get("id")
                
                # Deserialize raw_data from JSON
                raw_data_str = candidate.get("raw_data")
                raw_data = {}
                if raw_data_str:
                    try:
                        import json
                        raw_data = json.loads(raw_data_str)
                    except Exception:
                        pass

                # Reconstruct NewsItem for the adapter
                news_item = NewsItem(
                    source=candidate.get("source"),
                    source_id=candidate.get("source_id"),
                    title=candidate.get("title"),
                    url=candidate.get("url"),
                    raw_data=raw_data
                )
                
                is_paused = (await run_db_blocking(self.db.get_setting, "is_paused", "false")) == "true"
                
                if score >= AUTO_PUBLISH_THRESHOLD and not is_paused and not published_any:
                    # A. Auto-Publish!
                    logger.info(f"Auto-publishing candidate '{candidate.get('title')}' with score {score}")
                    
                    adapted = await self.adapter.adapt_news(news_item)
                    if adapted:
                        success = await self.publisher.publish_post_with_cover(
                            adapted["title"],
                            adapted["text"],
                            news_item_url=candidate.get("url"),
                            raw_data=raw_data
                        )
                        if success:
                            # Persist the primary Telegram side effect before
                            # attempting an optional secondary channel. This
                            # prevents a Threads outage from causing a duplicate
                            # Telegram post on the next run.
                            await run_db_blocking(
                                self.db.save_adapted_content,
                                item_id,
                                adapted["title"],
                                adapted["text"],
                                status='published',
                            )
                            await run_db_blocking(self.db.mark_published, item_id)

                            try:
                                await self.threads_pub.publish_post(
                                    f"{adapted['title']}\n\n{adapted['text']}"
                                )
                            except Exception as exc:
                                logger.warning(
                                    "Optional Threads publish failed for item %s (%s)",
                                    item_id,
                                    type(exc).__name__,
                                )
                            summary["published"] += 1
                            published_any = True
                            continue
                        else:
                            # If publishing failed, save adapted content and keep in queue
                            await run_db_blocking(
                                self.db.save_adapted_content,
                                item_id,
                                adapted["title"],
                                adapted["text"],
                                status='pending_review',
                            )
                            summary["queued"] += 1
                            continue
                    else:
                        logger.warning(f"Adaptation failed for auto-publish candidate {item_id}. Moving to pending_review to prevent retry loop.")
                        await run_db_blocking(
                            self.db.update_scoring,
                            item_id,
                            score,
                            candidate.get("score_reason"),
                            status='pending_review',
                        )
                        summary["queued"] += 1
                        continue
                
                if score >= QUEUE_THRESHOLD or (score >= AUTO_PUBLISH_THRESHOLD and (is_paused or published_any)):
                    # B. Add to review queue
                    logger.info(f"Queuing candidate '{candidate.get('title')}' with score {score}")
                    
                    # If we've already adapted enough items in this run, keep this one in 'parsed' status
                    # so it will be adapted/processed in the next run.
                    if adapted_count >= max_adaptations_per_run:
                        logger.info(f"Skipping adaptation for '{candidate.get('title')}' in this run (max_adaptations_per_run reached).")
                        # Transition to pending_review but mark text as None/waiting
                        await run_db_blocking(
                            self.db.update_scoring,
                            item_id,
                            score,
                            candidate.get("score_reason"),
                            status='pending_review',
                        )
                        summary["queued"] += 1
                        await self._send_moderation_notification(item_id, candidate.get("title"), score, candidate.get("score_reason"), None, None, candidate.get("source"))
                        continue
                    
                    # Adapt text beforehand so it is ready for approval in Telegram Bot
                    adapted = await self.adapter.adapt_news(news_item)
                    if adapted:
                        await run_db_blocking(
                            self.db.save_adapted_content,
                            item_id,
                            adapted["title"],
                            adapted["text"],
                            status='pending_review',
                        )
                        summary["queued"] += 1
                        adapted_count += 1
                        await self._send_moderation_notification(item_id, candidate.get("title"), score, candidate.get("score_reason"), adapted["title"], adapted["text"], candidate.get("source"))
                    else:
                        await run_db_blocking(
                            self.db.update_scoring,
                            item_id,
                            score,
                            candidate.get("score_reason"),
                            status='pending_review',
                        )
                        summary["queued"] += 1
                        await self._send_moderation_notification(item_id, candidate.get("title"), score, candidate.get("score_reason"), None, None, candidate.get("source"))
                else:
                    # C. Reject
                    await run_db_blocking(
                        self.db.update_scoring,
                        item_id,
                        score,
                        candidate.get("score_reason"),
                        status='rejected',
                    )
                    
        except Exception as e:
            logger.error(f"Error in decision/publishing phase: {e}")
            summary["errors"] += 1

        logger.info(f"Pipeline run complete: {summary}")
        return summary

    async def _send_moderation_notification(self, item_id: int, original_title: str, score: int, reason: str, adapted_title: str, adapted_text: str, source: str):
        configured_admin = (os.getenv("TELEGRAM_ADMIN_CHAT_ID") or "").strip()
        environment = (os.getenv("ENVIRONMENT") or "").strip().lower()
        is_production = environment in {"production", "prod"} or bool(
            os.getenv("RENDER_EXTERNAL_URL")
        )
        admin_chat_id = configured_admin
        if not admin_chat_id and not is_production:
            admin_chat_id = await run_db_blocking(self.db.get_setting, "admin_chat_id")
        if not admin_chat_id:
            logger.info("No trusted admin chat is configured; skipping moderation notification")
            return

        from smm_engine.config import TELEGRAM_BOT_TOKEN
        if not TELEGRAM_BOT_TOKEN:
            return

        preview_title = self.publisher._escape_html(adapted_title) if adapted_title else "<i>Без заголовка (будет адаптирован при публикации)</i>"
        preview_text = self.publisher._format_markdown_to_html(adapted_text) if adapted_text else "<i>Текст не адаптирован (будет адаптирован при публикации)</i>"
        
        msg = (
            f"<b>🔔 Новость на модерацию (ID: {item_id})</b>\n"
            f"<b>Источник:</b> {source}\n"
            f"<b>Оригинал:</b> {self.publisher._escape_html(original_title)}\n"
            f"<b>Скоринг:</b> {score}/100\n"
            f"<b>Причина:</b> {self.publisher._escape_html(reason)}\n\n"
            f"--- <b>ПРЕВЬЮ ПОСТА</b> ---\n"
            f"<b>{preview_title}</b>\n\n"
            f"{preview_text}"
        )
        
        keyboard = {
            "inline_keyboard": [
                [
                    {"text": "✅ Опубликовать", "callback_data": f"approve_{item_id}"},
                    {"text": "❌ В корзину", "callback_data": f"reject_{item_id}"},
                    {"text": "🗑️ В мусор", "callback_data": f"trash_{item_id}"}
                ]
            ]
        }
        
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
        payload = {
            "chat_id": int(admin_chat_id),
            "text": msg,
            "parse_mode": "HTML",
            "reply_markup": keyboard
        }
        
        import httpx
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.post(url, json=payload, timeout=10)
                logger.info(
                    "Telegram moderation notification returned status %s",
                    resp.status_code,
                )
        except Exception as exc:
            logger.error(
                "Telegram moderation notification failed (%s)",
                type(exc).__name__,
            )
