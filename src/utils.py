"""Utility functions for rate limiting, logging, and file I/O."""

import asyncio
import json
import logging
import os
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

from .models import SearchRun

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("lead-hunter")


async def rate_limit(seconds: float, label: str = "") -> None:
    """Wait between actions to be respectful to websites."""
    if seconds > 0:
        logger.info(f"Waiting {seconds}s{f' ({label})' if label else ''}...")
        await asyncio.sleep(seconds)


def deduplicate_urls(urls: list[dict[str, str]]) -> list[dict[str, str]]:
    """Deduplicate company entries by domain name.

    Args:
        urls: List of dicts with at least 'url' key

    Returns:
        Deduplicated list keeping first occurrence
    """
    seen_domains: set[str] = set()
    unique: list[dict[str, str]] = []

    for entry in urls:
        domain = urlparse(entry["url"]).netloc.lower()
        # Strip www. prefix for comparison
        domain = domain.removeprefix("www.")
        if domain and domain not in seen_domains:
            seen_domains.add(domain)
            unique.append(entry)

    return unique


def save_results(run: SearchRun, output_dir: str = "output") -> str:
    """Save search run results to a JSON file.

    Returns:
        Path to the saved file
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Generate filename from config and date
    safe_config = run.search_config.replace(" ", "_").replace("&", "and").lower()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"leads_{safe_config}_{timestamp}.json"
    filepath = output_path / filename

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(run.model_dump(), f, indent=2, ensure_ascii=False)

    logger.info(f"Results saved to {filepath}")
    return str(filepath)


def load_results(filepath: str) -> SearchRun:
    """Load search run results from a JSON file."""
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    return SearchRun(**data)


def get_gemini_api_key() -> str:
    """Get Google Gemini API key from environment."""
    key = os.environ.get("GEMINI_API_KEY", "")
    if not key:
        raise ValueError(
            "GEMINI_API_KEY not set. Add it to lead-hunter/.env or export it.\n"
            "Get a free key at: https://aistudio.google.com/apikey"
        )
    return key


def truncate_text(text: str, max_length: int = 500) -> str:
    """Truncate text to max length, adding ellipsis if needed."""
    if len(text) <= max_length:
        return text
    return text[:max_length] + "..."
