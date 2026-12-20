import difflib
import logging
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

_NORMALIZE_TRANSLATION_TABLE = str.maketrans(
    {
        char: " "
        for char in (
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
        )
    }
)


class Deduplicator:
    def __init__(self, similarity_threshold: float = 0.75):
        self.similarity_threshold = similarity_threshold

    def calculate_similarity(self, title1: str, title2: str) -> float:
        """Calculates fuzzy similarity between two titles (0.0 to 1.0)"""
        if not title1 or not title2:
            return 0.0

        # Normalize titles: lowercase and strip punctuation/extra spaces
        t1 = self._normalize(title1)
        t2 = self._normalize(title2)

        # Calculate ratio
        return difflib.SequenceMatcher(None, t1, t2).ratio()

    def _normalize(self, text: str) -> str:
        return " ".join(text.lower().translate(_NORMALIZE_TRANSLATION_TABLE).split())

    def prepare_recent_items(
        self, recent_items: List[Dict[str, Any]]
    ) -> List[Tuple[str, Dict[str, Any]]]:
        """Pre-normalizes recent item titles once for repeated duplicate checks."""
        prepared: List[Tuple[str, Dict[str, Any]]] = []
        for item in recent_items:
            raw_title = item.get("title")
            if not raw_title:
                continue
            prepared.append((self._normalize(raw_title), item))
        return prepared

    def find_duplicate(
        self,
        title: str,
        recent_items: Optional[List[Dict[str, Any]]] = None,
        prepared_recent_items: Optional[List[Tuple[str, Dict[str, Any]]]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Compares title against a list of recent items, returns duplicate item if found"""
        if not title:
            return None

        entries = (
            prepared_recent_items
            if prepared_recent_items is not None
            else self.prepare_recent_items(recent_items or [])
        )
        if not entries:
            return None

        normalized_title = self._normalize(title)
        matcher = difflib.SequenceMatcher(None, "", normalized_title)
        threshold = self.similarity_threshold

        for normalized_recent, item in entries:
            matcher.set_seq1(normalized_recent)
            if matcher.real_quick_ratio() < threshold:
                continue
            if matcher.quick_ratio() < threshold:
                continue
            similarity = matcher.ratio()
            if similarity >= threshold:
                logger.info(
                    f"Fuzzy duplicate detected: '{title}' and '{item.get('title')}' (similarity: {similarity:.2f})"
                )
                return item
        return None
